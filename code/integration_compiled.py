# Compiled (Numba) version of the income integration, used in the transition paths and GE (speed).
from __future__ import annotations

import math
import threading
import numpy as np
import scipy.sparse as sp
from scipy.special import roots_legendre
from numba import njit

import integration as I
from transition_paths import IncomeIntegration


@njit(cache=True)
def _mass(lo,hi):
    if hi<=lo:return 0.
    rt=math.sqrt(2.)
    if lo>=0:return max(.5*(math.erfc(lo/rt)-math.erfc(hi/rt)),0.)
    return max(.5*(math.erfc(-hi/rt)-math.erfc(-lo/rt)),0.)


@njit(cache=True)
def _coeff(piece,xp,cp,amin):
    if piece==0:return 1.,amin,0.
    j=min(piece-1,len(xp)-2)
    slope=(cp[j+1]-cp[j])/(xp[j+1]-xp[j])
    k=len(xp)-1 if piece==len(xp) else j
    return slope,xp[k],cp[k]


@njit(cache=True,nogil=True)
def _kernel(A,base,q,xp,cp,grid,mu,sd,gamma,gx,gw,static_exp,static_weight,
            want_mu,want_reports,want_transport,log_lower,log_upper,D):
    na=len(A);nk=len(base);npieces=len(xp)
    C=np.zeros(na);MU=np.zeros(na);Lam=np.zeros(na)
    total=0
    direct=len(D)>0;Dend=np.zeros(len(grid));source_mass=np.zeros(na)
    if want_transport and not direct:
        for i in range(na):
            for k in range(nk):
                if log_upper[k]<=log_lower[k]:continue
                first=np.searchsorted(xp,A[i]+base[k]*math.exp(log_lower[k]),side='right')
                last=np.searchsorted(xp,A[i]+base[k]*math.exp(log_upper[k]),side='left')
                total+=last-first+1
    rows=np.empty(2*total,dtype=np.int64);cols=np.empty(2*total,dtype=np.int64);vals=np.empty(2*total)
    pos=0;root2pi=math.sqrt(2*math.pi)
    for i in range(na):
        for k in range(nk):
            lo,hi=log_lower[k],log_upper[k]
            if hi<=lo:continue
            first=np.searchsorted(xp,A[i]+base[k]*math.exp(lo),side='right')
            last=np.searchsorted(xp,A[i]+base[k]*math.exp(hi),side='left')
            for piece in range(first,last+1):
                left=lo;right=hi
                if piece>0:
                    gap=xp[piece-1]-A[i]
                    if gap>0:left=max(left,math.log(gap/base[k]))
                if piece<npieces:
                    gap=xp[piece]-A[i]
                    if gap<=0:continue
                    right=min(right,math.log(gap/base[k]))
                if right<=left:continue
                slope,xref,cref=_coeff(piece,xp,cp,grid[0])
                mass=_mass((left-mu)/sd,(right-mu)/sd)
                first_moment=base[k]*math.exp(mu+.5*sd*sd)*_mass((left-mu-sd*sd)/sd,(right-mu-sd*sd)/sd)
                source_mass[i]+=q[k]*mass
                if want_reports:
                    C[i]+=q[k]*(mass*(cref+slope*(A[i]-xref))+slope*first_moment)
                    if piece==0:Lam[i]+=q[k]*mass
                if want_mu:
                    integral=0.
                    if first==last and left==mu-8*sd and right==mu+8*sd:
                        for j in range(len(static_exp)):
                            c=cref+slope*(A[i]-xref+base[k]*static_exp[j])
                            if c<=0:raise ValueError('Nonpositive consumption in compiled Euler expectation')
                            utility=1./c if gamma==1. else c**(-gamma)
                            integral+=static_weight[j]*utility
                    else:
                        count=max(int(math.ceil((right-left)/(2*sd))),1)
                        width=(right-left)/count
                        for part in range(count):
                            lower=left+part*width;upper=left+(part+1)*width
                            mid=.5*(lower+upper);half=.5*(upper-lower)
                            raw=0.;value=0.
                            for j in range(len(gx)):
                                xi=mid+half*gx[j]
                                weight=half*gw[j]*math.exp(-.5*((xi-mu)/sd)**2)/(sd*root2pi)
                                c=cref+slope*(A[i]-xref+base[k]*math.exp(xi))
                                if c<=0:raise ValueError('Nonpositive consumption in compiled Euler expectation')
                                utility=1./c if gamma==1. else c**(-gamma)
                                raw+=weight;value+=weight*utility
                            probability=_mass((lower-mu)/sd,(upper-mu)/sd)
                            if raw>0:integral+=value*probability/raw
                    MU[i]+=q[k]*integral
                if want_transport:
                    if piece==0:
                        cell=0;lower_weight=mass
                    elif piece==npieces:
                        cell=len(grid)-2;lower_weight=0.
                    else:
                        cell=piece-1
                        expected_a=mass*(xref-cref+(1-slope)*(A[i]-xref))+(1-slope)*first_moment
                        lower_weight=(grid[cell+1]*mass-expected_a)/(grid[cell+1]-grid[cell])
                        lower_weight=min(max(lower_weight,0.),mass)
                    if direct:
                        Dend[cell]+=q[k]*lower_weight*D[i]
                        Dend[cell+1]+=q[k]*(mass-lower_weight)*D[i]
                    else:
                        rows[pos]=cell;rows[pos+1]=cell+1
                        cols[pos]=i;cols[pos+1]=i
                        vals[pos]=q[k]*lower_weight;vals[pos+1]=q[k]*(mass-lower_weight)
                        pos+=2
    return C,MU,Lam,rows[:pos],cols[:pos],vals[:pos],Dend,source_mass


class CompiledIncomeIntegration(IncomeIntegration):
    supports_threads=True
    def __init__(self):
        self._rules={};self._local=threading.local()

    def _rule(self,mu,sd,nodes):
        key=(float(mu),float(sd),int(nodes))
        if key not in self._rules:
            gx,gw=roots_legendre(nodes)
            simple=dict(log_left=np.array([mu-8*sd]),log_right=np.array([mu+8*sd]))
            quad=I.quadrature_on_intervals(simple,mu,sd,nodes=nodes)
            self._rules[key]=(gx,gw,np.exp(quad['xi']).ravel(),quad['weight'].ravel())
        return self._rules[key]

    @staticmethod
    def _key(A,base,q,xp,cp,grid,mu,sd,context):
        target=context.get('targeting') or {}
        return tuple((np.asarray(v).ctypes.data,np.asarray(v).shape) for v in (A,base,q,xp,cp,grid))+(float(mu),float(sd),
            float(target.get('income_cutoff',0.)),float(target.get('amplitude',0.)))

    def _run(self,A,base,q,xp,cp,grid,mu,sd,*,nodes,eis,context,mu_report,level_report,transport,D=None):
        if sd==0 or np.any(base<=0):
            output=super().expectation(A,base,q,xp,cp,mu,sd,nodes=nodes,eis=eis,context=context,
                compute_mu=mu_report,compute_c=level_report)
            if level_report:output['lambda']=super().constrained(A,base,q,xp[0],mu,sd,context=context)
            L=super().transport(A,base,q,xp,cp,grid,mu,sd,context=context) if transport else None
            if D is not None:return output,L@D,float(np.max(abs(np.asarray(L.sum(axis=0)).ravel()-(1. if sd==0 else I._normal_mass(-8,8)))))
            return output,L
        if transport and (len(xp)!=len(grid) or not np.allclose(xp-cp,grid,rtol=0,
                atol=16*np.finfo(float).eps*max(1.,float(np.max(abs(grid)))))):
            raise ValueError('Compiled Young operator requires common EGM/distribution grid')
        gx,gw,static_exp,static_weight=self._rule(mu,sd,nodes)
        C=np.zeros(len(A));MU=np.zeros(len(A));Lam=np.zeros(len(A));L=sp.csr_matrix((len(grid),len(A))) if transport and D is None else None
        Dend=np.zeros(len(grid));source_mass=np.zeros(len(A))
        for aa,bb,qq,bounds in self._branches(A,base,q,mu,sd,context):
            low,high=(mu-8*sd,mu+8*sd) if bounds is None else bounds
            values=_kernel(np.asarray(aa),np.asarray(bb),np.asarray(qq),np.asarray(xp),np.asarray(cp),np.asarray(grid),
                mu,sd,1/eis,gx,gw,static_exp,static_weight,mu_report,level_report,transport,
                np.full(len(bb),low),np.full(len(bb),high),np.empty(0) if D is None else np.asarray(D))
            C+=values[0];MU+=values[1];Lam+=values[2]
            if transport and D is None:
                L=L+sp.coo_matrix((values[5],(values[3],values[4])),shape=L.shape).tocsr()
            if D is not None:Dend+=values[6];source_mass+=values[7]
        output={}
        if mu_report:output['mu']=MU
        if level_report:output.update(c=C,**{'lambda':Lam})
        if D is not None:return output,Dend,float(np.max(abs(source_mass-I._normal_mass(-8,8))))
        if transport:L.eliminate_zeros()
        return output,L

    def forward(self,A,base,q,xp,cp,grid,mu,sd,D,*,nodes,eis,context):
        return self._run(A,base,q,xp,cp,grid,mu,sd,nodes=nodes,eis=eis,context=context,
            mu_report=False,level_report=True,transport=True,D=D)

    def expectation(self,A,base,q,xp,cp,mu,sd,*,nodes,eis,context,compute_mu=True,compute_c=True):
        model=context.get('model');grid=model.a if model is not None else xp-cp
        want_transport=compute_c and not compute_mu
        output,L=self._run(A,base,q,xp,cp,grid,mu,sd,nodes=nodes,eis=eis,context=context,
            mu_report=compute_mu,level_report=compute_c,transport=want_transport)
        if want_transport:self._local.cached=(self._key(A,base,q,xp,cp,grid,mu,sd,context),L,(A,base,q,xp,cp,grid))
        return output

    def transport(self,A,base,q,xp,cp,asset_grid,mu,sd,*,context):
        key=self._key(A,base,q,xp,cp,asset_grid,mu,sd,context)
        cached=getattr(self._local,'cached',None)
        if cached is not None and cached[0]==key:return cached[1]
        model=context.get('model')
        return self._run(A,base,q,xp,cp,asset_grid,mu,sd,nodes=getattr(model,'nodes',16),
            eis=getattr(model,'eis',1.),context=context,mu_report=False,level_report=False,transport=True)[1]
