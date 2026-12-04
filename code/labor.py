# Household with endogenous labor supply (household-labor closures): a general Python version, and a faster Numba-compiled one used when EIS = Frisch = 1 (the paper's case).
from __future__ import annotations

import math
import threading

import numpy as np
import scipy.sparse as sp
from numba import njit
from scipy.sparse import coo_matrix
from scipy.special import roots_legendre

import integration as I
from integration import TRUNC, quadrature_on_intervals
from integration_compiled import _mass


def power_budget_root(H,K,p,tolerance=2e-13):
    H,K=np.broadcast_arrays(np.asarray(H,float),np.asarray(K,float))
    if np.any(K<=0) or p<=0:
        raise ValueError("Positive wage and curvature are required")
    if abs(p-1.)<1e-14:
        radical=np.hypot(H,2*np.sqrt(K))
        return np.where(H>=0,.5*(H+radical),2*K/(radical-H))
    lower=np.maximum(H,0.)
    upper=lower+np.power(K,1/(1+p))
    c=upper.copy()
    for _ in range(100):
        power=K*c**(-p)
        residual=c-H-power
        if np.max(np.abs(residual)/np.maximum(c,1.))<tolerance:
            return c
        lower=np.where(residual<0,c,lower)
        upper=np.where(residual>=0,c,upper)
        proposed=c-residual/(1+p*power/c)
        c=np.where((proposed>lower)&(proposed<upper),proposed,.5*(lower+upper))
    raise RuntimeError("Constrained labor budget root did not converge")


def _parameters(context,eis):
    model=context.get("model")
    chi=float(context.get("chi",getattr(model,"chi",1.)))
    frisch=float(context.get("frisch",getattr(model,"frisch",1.)))
    if min(chi,frisch,eis)<=0:
        raise ValueError("chi, frisch and eis must be positive")
    wage_unit=(float(context["wage_unit"]) if "wage_unit" in context else
        float(getattr(model,"aftertax_income",.726))*float(context.get("labor_scale",1.)))
    dividend_coefficient=float(context.get("dividend_coefficient",
        float(context.get("dividend_income",0.))/wage_unit))
    return chi,frisch,frisch/eis,wage_unit,dividend_coefficient


def labor_pieces(A,w,xp,cp,eis=1.,frisch=1.,chi=1.):
    A,w=np.broadcast_arrays(np.asarray(A,float),np.asarray(w,float))
    D=w**(1+frisch)/chi**frisch
    power=cp**(-frisch/eis)
    left=np.zeros(A.shape,dtype=np.int64)
    right=np.full(A.shape,len(xp),dtype=np.int64)
    for _ in range(int(np.ceil(np.log2(len(xp)+1)))+1):
        active=left<right
        if not np.any(active):break
        mid=(left+right)//2
        k=np.minimum(mid,len(xp)-1)
        below=xp[k]-D*power[k]<=A
        left=np.where(active&below,mid+1,left)
        right=np.where(active&~below,mid,right)
    return left


def values_on_pieces(A,w,piece,xp,cp,eis=1.,frisch=1.,chi=1.):
    A,w,piece=np.broadcast_arrays(np.asarray(A,float),np.asarray(w,float),np.asarray(piece,int))
    p=frisch/eis
    D=w**(1+frisch)/chi**frisch
    index=np.clip(piece-1,0,len(xp)-2)
    uc0,uc1=cp[index]**(-p),cp[index+1]**(-p)
    m0=xp[index]-D*uc0
    span=xp[index+1]-xp[index]-D*(uc1-uc0)
    theta=(A-m0)/span
    c=cp[index]+theta*(cp[index+1]-cp[index])
    n=(w/chi)**frisch*(uc0+theta*(uc1-uc0))
    grid=xp-cp
    saving=grid[index]+theta*(grid[index+1]-grid[index])
    dc_dA=(cp[index+1]-cp[index])/span
    dn_dA=(w/chi)**frisch*(uc1-uc0)/span
    da_dA=(grid[index+1]-grid[index])/span
    constrained=piece==0
    if np.any(constrained):
        cc=power_budget_root(A[constrained]-grid[0],D[constrained],p)
        c=np.array(c,copy=True);n=np.array(n,copy=True);saving=np.array(saving,copy=True)
        dc_dA=np.array(dc_dA,copy=True);dn_dA=np.array(dn_dA,copy=True);da_dA=np.array(da_dA,copy=True)
        c[constrained]=cc
        n[constrained]=(w[constrained]/chi)**frisch*cc**(-p)
        saving[constrained]=grid[0]
        dc_dA[constrained]=1/(1+p*D[constrained]*cc**(-p-1))
        dn_dA[constrained]=-p*n[constrained]/cc*dc_dA[constrained]
        da_dA[constrained]=0.
    if np.any(c<=0) or np.any(n<0):
        raise RuntimeError("Labor policy continuation produced nonpositive c or negative hours")
    return dict(c=c,n=n,a=saving,index=index,theta=theta,piece=piece,
        constrained=constrained,dc_dA=dc_dA,dn_dA=dn_dA,da_dA=da_dA,
        wage_income=w*n)


def evaluate_labor(A,w,xp,cp,eis=1.,frisch=1.,chi=1.):
    piece=labor_pieces(A,w,xp,cp,eis,frisch,chi)
    return values_on_pieces(A,w,piece,xp,cp,eis,frisch,chi)


def labor_intervals(A,base,xp,cp,mu,sd,eis=1.,frisch=1.,chi=1.,dividend_coefficient=0.):
    A,base,xp,cp=[np.asarray(v,float) for v in (A,base,xp,cp)]
    if sd<=0 or np.any(np.diff(xp)<=0) or np.any(np.diff(cp)<-1e-12):
        raise ValueError("Positive noise and increasing EGM policies are required")
    cond_A,cond_base=np.repeat(A,len(base)),np.tile(base,len(A))
    low,high=mu-TRUNC*sd,mu+TRUNC*sd
    if dividend_coefficient:
        if abs(frisch-1)>1e-14:
            raise NotImplementedError("Correlated wage dividends currently require the paper's Frisch=1")
        kappa=float(dividend_coefficient)
        wlow,whigh=cond_base*np.exp(low),cond_base*np.exp(high)
        first=labor_pieces(cond_A+np.minimum(kappa*wlow,kappa*whigh),wlow,xp,cp,eis,frisch,chi)
        last=labor_pieces(cond_A+np.maximum(kappa*wlow,kappa*whigh),whigh,xp,cp,eis,frisch,chi)
        counts=last-first
        pair=np.repeat(np.arange(len(cond_A)),counts)
        start=np.cumsum(counts)-counts
        knot=np.repeat(first,counts)+np.arange(len(pair))-np.repeat(start,counts)
        coefficient=cp[knot]**(-1/eis)/chi
        gap=xp[knot]-cond_A[pair]
        discriminant=kappa*kappa+4*coefficient*gap
        radical=np.sqrt(np.maximum(discriminant,0.))
        roots=[(-kappa+radical)/(2*coefficient),(-kappa-radical)/(2*coefficient)]
        all_pairs=[np.arange(len(cond_A)),np.arange(len(cond_A))]
        all_xi=[np.full(len(cond_A),low),np.full(len(cond_A),high)]
        for root in roots:
            with np.errstate(divide="ignore",invalid="ignore"):
                xi=np.log(root/cond_base[pair])
            valid=(discriminant>=0)&(root>0)&(xi>low)&(xi<high)
            all_pairs.append(pair[valid]);all_xi.append(xi[valid])
        pairs=np.concatenate(all_pairs);xis=np.concatenate(all_xi)
        order=np.lexsort((xis,pairs));pairs,xis=pairs[order],xis[order]
        keep=(pairs[1:]==pairs[:-1])&(xis[1:]>xis[:-1])
        pair=pairs[:-1][keep];left,right=xis[:-1][keep],xis[1:][keep]
        wmid=cond_base[pair]*np.exp(.5*(left+right))
        piece=labor_pieces(cond_A[pair]+kappa*wmid,wmid,xp,cp,eis,frisch,chi)
        return dict(A=cond_A[pair],base=cond_base[pair],piece=piece,
            source=pair//len(base),atom=pair%len(base),log_left=left,log_right=right,
            n_source=len(A),n_atoms=len(base))
    first=labor_pieces(cond_A,cond_base*np.exp(low),xp,cp,eis,frisch,chi)
    last=labor_pieces(cond_A,cond_base*np.exp(high),xp,cp,eis,frisch,chi)
    counts=last-first+1
    if np.any(counts<1):raise RuntimeError("Nonmonotone wage-dependent cash grid")
    pair=np.repeat(np.arange(len(cond_A)),counts)
    start=np.cumsum(counts)-counts
    piece=np.repeat(first,counts)+np.arange(len(pair))-np.repeat(start,counts)
    p=frisch/eis
    def boundary(k,missing):
        use=(k>=0)&(k<len(xp))
        safe=np.clip(k,0,len(xp)-1)
        gap=xp[safe]-cond_A[pair]
        with np.errstate(divide="ignore",invalid="ignore"):
            value=(np.log(gap)+p*np.log(cp[safe])+frisch*np.log(chi)
                   -(1+frisch)*np.log(cond_base[pair]))/(1+frisch)
        value=np.where(gap>0,value,-np.inf)
        return np.where(use,value,missing)
    left=np.maximum(low,boundary(piece-1,-np.inf))
    right=np.minimum(high,boundary(piece,np.inf))
    keep=right>left
    pair,piece,left,right=[v[keep] for v in (pair,piece,left,right)]
    return dict(A=cond_A[pair],base=cond_base[pair],piece=piece,
        source=pair//len(base),atom=pair%len(base),log_left=left,log_right=right,
        n_source=len(A),n_atoms=len(base))


class LaborAdapter:
    def __init__(self,nodes=16):self.nodes=int(nodes)

    def _points(self,A,base,q,xp,cp,mu,sd,nodes,eis,context):
        chi,frisch,p,wage_unit,dividend_coefficient=_parameters(context,eis)
        A,base,q,xp,cp=[np.asarray(v,float) for v in (A,base,q,xp,cp)]
        if sd==0:
            source=np.repeat(np.arange(len(A)),len(base))
            atom=np.tile(np.arange(len(base)),len(A))
            wage=base[atom]*np.exp(mu)
            values=evaluate_labor(A[source]+dividend_coefficient*wage,wage,xp,cp,eis,frisch,chi)
            return dict(source=source,atom=atom,weight=q[atom],wage=wage,
                values=values,n_source=len(A),wage_unit=wage_unit,quadrature_shape=None)
        it=labor_intervals(A,base,xp,cp,mu,sd,eis,frisch,chi,dividend_coefficient)
        rule=quadrature_on_intervals(it,mu,sd,nodes=nodes)
        j=rule["interval"]
        wage=it["base"][j,None]*np.exp(rule["xi"])
        values=values_on_pieces(it["A"][j,None]+dividend_coefficient*wage,wage,it["piece"][j,None],xp,cp,eis,frisch,chi)
        source=np.broadcast_to(it["source"][j,None],wage.shape)
        atom=np.broadcast_to(it["atom"][j,None],wage.shape)
        weight=rule["weight"]*q[atom]
        return dict(source=source,atom=atom,weight=weight,wage=wage,values=values,
            n_source=len(A),wage_unit=wage_unit,quadrature_shape=wage.shape)

    def expectation(self,A,base,q,xp,cp,mu,sd,*,nodes=16,eis=1.,context=None,
                    compute_mu=True,compute_c=True):
        context={} if context is None else context
        points=self._points(A,base,q,xp,cp,mu,sd,nodes,eis,context)
        values=points["values"]
        source,weight=points["source"].ravel(),points["weight"].ravel()
        def aggregate(v):
            return np.bincount(source,weights=weight*np.asarray(v).ravel(),minlength=len(A))
        result={}
        if compute_mu:result["mu"]=aggregate(values["c"]**(-1/eis))
        if compute_c:
            for key in ("c","n","wage_income","dc_dA","dn_dA","da_dA"):
                result[key]=aggregate(values[key])
            result["lambda"]=aggregate(values["constrained"])
            result["effective_labor"]=aggregate(values["n"]*points["wage"]/points["wage_unit"])
        return result

    def transport(self,A,base,q,xp,cp,asset_grid,mu,sd,*,context=None):
        context={} if context is None else context
        model=context.get("model")
        eis=float(context.get("eis",getattr(model,"eis",1.)))
        nodes=int(context.get("nodes",getattr(model,"nodes",self.nodes)))
        points=self._points(A,base,q,xp,cp,mu,sd,nodes,eis,context)
        values=points["values"]
        grid=np.asarray(asset_grid,float)
        saving=np.clip(values["a"],grid[0],grid[-1])
        upper=np.clip(np.searchsorted(grid,saving,side="right"),1,len(grid)-1)
        lower=upper-1
        frac=(saving-grid[lower])/(grid[upper]-grid[lower])
        source=points["source"]
        weight=points["weight"]
        if saving.ndim==2 and np.all(lower==lower[:,:1]):
            lo,up=lower[:,0],upper[:,0]
            col=source[:,0]
            vlo=np.sum(weight*(1-frac),axis=1)
            vup=np.sum(weight*frac,axis=1)
        else:
            lo,up,col=lower.ravel(),upper.ravel(),source.ravel()
            vlo,vup=(weight*(1-frac)).ravel(),(weight*frac).ravel()
        matrix=coo_matrix((np.r_[vlo,vup],(np.r_[lo,up],np.r_[col,col])),shape=(len(grid),len(A))).tocsr()
        matrix.eliminate_zeros()
        return matrix


# Compiled version

@njit(cache=True,inline='always')
def _piece(A,w,xp,cp,chi):
    power=w*w/chi;left=0;right=len(xp)
    while left<right:
        mid=(left+right)//2
        if xp[mid]-power/cp[mid]<=A:left=mid+1
        else:right=mid
    return left


@njit(cache=True,nogil=True)
def _intervals(A,base,xp,cp,mu,sd,chi,kappa):
    sources=[];atoms=[];pieces=[];lefts=[];rights=[]
    scratch=np.empty(2*len(xp)+2)
    low=mu-8*sd;high=mu+8*sd
    exp_low=math.exp(low);exp_high=math.exp(high);log_chi=math.log(chi)
    for i in range(len(A)):
        for atom in range(len(base)):
            b=base[atom];wlow=b*exp_low;whigh=b*exp_high
            if kappa==0:
                first=_piece(A[i],wlow,xp,cp,chi)
                last=_piece(A[i],whigh,xp,cp,chi)
            else:
                first=_piece(A[i]+min(kappa*wlow,kappa*whigh),wlow,xp,cp,chi)
                last=_piece(A[i]+max(kappa*wlow,kappa*whigh),whigh,xp,cp,chi)
            scratch[0]=low;scratch[1]=high;n=2
            for knot in range(first,last):
                gap=xp[knot]-A[i]
                if kappa==0:
                    if gap>0:
                        cut=.5*(math.log(gap)+math.log(cp[knot])+log_chi-2*math.log(b))
                        if cut>low and cut<high:scratch[n]=cut;n+=1
                else:
                    coefficient=(1/cp[knot])/chi
                    discriminant=kappa*kappa+4*coefficient*gap
                    if discriminant>=0:
                        radical=math.sqrt(discriminant)
                        for sign in (1.,-1.):
                            root=(-kappa+sign*radical)/(2*coefficient)
                            if root>0:
                                cut=math.log(root/b)
                                if cut>low and cut<high:scratch[n]=cut;n+=1
            for j in range(1,n):
                value=scratch[j];k=j-1
                while k>=0 and scratch[k]>value:
                    scratch[k+1]=scratch[k];k-=1
                scratch[k+1]=value
            previous=scratch[0]
            for j in range(1,n):
                right=scratch[j]
                if right>previous:
                    if kappa==0:
                        wage=b*math.exp(.5*(previous+right))
                        pc=_piece(A[i],wage,xp,cp,chi)
                    else:
                        wage=b*math.exp(.5*(previous+right))
                        pc=_piece(A[i]+kappa*wage,wage,xp,cp,chi)
                    sources.append(i);atoms.append(atom);pieces.append(pc)
                    lefts.append(previous);rights.append(right)
                    previous=right
    return (np.asarray(sources),np.asarray(atoms),np.asarray(pieces),
            np.asarray(lefts),np.asarray(rights))


def labor_intervals_unit(A,base,xp,cp,mu,sd,chi=1.,dividend_coefficient=0.):
    A,base,xp,cp=[np.asarray(value,dtype=float) for value in (A,base,xp,cp)]
    if sd<=0 or np.any(np.diff(xp)<=0) or np.any(np.diff(cp)<-1e-12):
        raise ValueError('Positive noise and increasing EGM policies are required')
    source,atom,piece,left,right=_intervals(A,base,xp,cp,float(mu),float(sd),float(chi),float(dividend_coefficient))
    return dict(A=A[source],base=base[atom],piece=piece,source=source,atom=atom,
        log_left=left,log_right=right,n_source=len(A),n_atoms=len(base))


@njit(cache=True)
def _value(A,w,piece,xp,cp,chi):
    j=min(max(piece-1,0),len(cp)-2);D=w*w/chi
    u0=1/cp[j];u1=1/cp[j+1]
    span=xp[j+1]-xp[j]-D*(u1-u0)
    theta=(A-xp[j]+D*u0)/span
    c=cp[j]+theta*(cp[j+1]-cp[j]);n=w/chi*(u0+theta*(u1-u0))
    a=xp[j]-cp[j]+theta*((xp[j+1]-cp[j+1])-(xp[j]-cp[j]))
    dc=(cp[j+1]-cp[j])/span;dn=w/chi*(u1-u0)/span
    da=((xp[j+1]-cp[j+1])-(xp[j]-cp[j]))/span
    if piece==0:
        H=A-(xp[0]-cp[0]);rad=math.sqrt(H*H+4*D)
        c=.5*(H+rad) if H>=0 else 2*D/(rad-H)
        n=w/(chi*c);a=xp[0]-cp[0]
        dc=1/(1+D/(c*c));dn=-n/c*dc;da=0.
    if c<=0 or n<0:raise ValueError('Invalid compiled labor policy')
    return c,n,a,dc,dn,da,j,theta


@njit(cache=True,nogil=True)
def _point_values(A,w,piece,xp,cp,chi):
    val=np.empty((6,len(A)));index=np.empty(len(A),np.int64);theta=np.empty(len(A))
    for k in range(len(A)):
        c,n,a,dc,dn,da,j,f=_value(A[k],w[k],piece[k],xp,cp,chi)
        val[0,k]=c;val[1,k]=n;val[2,k]=a;val[3,k]=dc;val[4,k]=dn;val[5,k]=da
        index[k]=j;theta[k]=f
    return val,index,theta


@njit(cache=True,nogil=True)
def _integrals(A,base,piece,source,atom,lower,upper,q,xp,cp,grid,mu,sd,chi,kappa,wageunit,
               gx,gw,static_exp,static_weight,want_mu,want_reports,want_transport,D):
    count=len(A);reports=np.zeros((9,count));M=np.zeros(count)
    direct=len(D)>0;Dend=np.zeros(len(grid));source_mass=np.zeros(count)
    rows=np.empty(2*len(source) if want_transport and not direct else 0,np.int64)
    cols=np.empty(len(rows),np.int64);weights=np.empty(len(rows));pos=0
    root2pi=math.sqrt(2*math.pi)
    for k in range(len(source)):
        i=source[k];at=atom[k];left=lower[k];right=upper[k];pc=piece[k]
        mass=_mass((left-mu)/sd,(right-mu)/sd);source_mass[i]+=q[at]*mass
        sums=np.zeros(9);u=0.;expected_a=0.
        whole=left==mu-8*sd and right==mu+8*sd
        parts=1 if whole else max(1,int(math.ceil((right-left)/(2*sd))))
        for part in range(parts):
            lo=left+part*(right-left)/parts;hi=left+(part+1)*(right-left)/parts
            mid=.5*(lo+hi);half=.5*(hi-lo)
            raw=0.;local=np.zeros(9);um=0.;ap=0.
            nn=len(static_exp) if whole else len(gx)
            for t in range(nn):
                if whole:w=base[k]*static_exp[t];weight=static_weight[t]
                else:
                    xi=mid+half*gx[t];w=base[k]*math.exp(xi)
                    weight=half*gw[t]*math.exp(-.5*((xi-mu)/sd)**2)/(sd*root2pi)
                c,n,a,dc,dn,da,j,theta=_value(A[i]+kappa*w,w,pc,xp,cp,chi)
                raw+=weight
                if want_mu:um+=weight/c
                if want_reports:
                    local[0]+=weight*c;local[1]+=weight*n;local[2]+=weight*w*n
                    local[3]+=weight*dc;local[4]+=weight*dn;local[5]+=weight*da
                    local[6]+=weight*(pc==0);local[7]+=weight*n*w/wageunit
                if want_transport:ap+=weight*min(max(a,grid[0]),grid[-1])
            probability=mass if whole else _mass((lo-mu)/sd,(hi-mu)/sd)
            scale=probability/raw if raw>0 else 0.
            u+=um*scale;expected_a+=ap*scale;sums+=local*scale
        M[i]+=q[at]*u
        if want_reports:reports[:,i]+=q[at]*sums
        if want_transport:
            cell=min(max(pc-1,0),len(grid)-2)
            if pc==0:lo_weight=mass
            elif pc==len(xp):lo_weight=0.
            else:lo_weight=min(max((grid[cell+1]*mass-expected_a)/(grid[cell+1]-grid[cell]),0.),mass)
            if direct:
                Dend[cell]+=q[at]*lo_weight*D[i];Dend[cell+1]+=q[at]*(mass-lo_weight)*D[i]
            else:
                rows[pos]=cell;rows[pos+1]=cell+1;cols[pos]=i;cols[pos+1]=i
                weights[pos]=q[at]*lo_weight;weights[pos+1]=q[at]*(mass-lo_weight);pos+=2
    return reports,M,rows[:pos],cols[:pos],weights[:pos],Dend,source_mass


@njit(cache=True,nogil=True)
def _euler_integrals(A,base,piece,source,atom,lower,upper,q,xp,cp,mu,sd,chi,kappa,
                     gx,gw,static_exp,static_weight):
    M=np.zeros(len(A));root2pi=math.sqrt(2*math.pi);inverse_chi=1/chi
    for k in range(len(source)):
        i=source[k];left=lower[k];right=upper[k];pc=piece[k]
        j=min(max(pc-1,0),len(cp)-2)
        c0=cp[j];dc=cp[j+1]-c0;u0=1/c0;du=1/cp[j+1]-u0
        x0=xp[j];dx=xp[j+1]-x0;amin=xp[0]-cp[0]
        a0=A[i];b=base[k];total=0.
        whole=left==mu-8*sd and right==mu+8*sd
        parts=1 if whole else max(1,int(math.ceil((right-left)/(2*sd))))
        for part in range(parts):
            lo=left+part*(right-left)/parts;hi=left+(part+1)*(right-left)/parts
            mid=.5*(lo+hi);half=.5*(hi-lo);raw=0.;integral=0.
            nn=len(static_exp) if whole else len(gx)
            for t in range(nn):
                if whole:w=b*static_exp[t];weight=static_weight[t]
                else:
                    xi=mid+half*gx[t];w=b*math.exp(xi)
                    weight=half*gw[t]*math.exp(-.5*((xi-mu)/sd)**2)/(sd*root2pi)
                D=w*w*inverse_chi;cash=a0+kappa*w
                if pc==0:
                    H=cash-amin;rad=math.sqrt(H*H+4*D)
                    c=.5*(H+rad) if H>=0 else 2*D/(rad-H)
                else:
                    theta=(cash-x0+D*u0)/(dx-D*du)
                    c=c0+theta*dc
                    if u0+theta*du<0:raise ValueError('Invalid compiled labor hours')
                if c<=0:raise ValueError('Invalid compiled labor consumption')
                raw+=weight;integral+=weight/c
            probability=_mass((lo-mu)/sd,(hi-mu)/sd)
            if raw>0:total+=integral*(probability/raw)
        M[i]+=q[atom[k]]*total
    return M


@njit(cache=True,nogil=True)
def _direct_integrals(A,base,piece,source,atom,lower,upper,q,xp,cp,grid,mu,sd,chi,kappa,wageunit,
                      gx,gw,static_exp,static_weight,D):
    reports=np.zeros((5,len(A)));Dend=np.zeros(len(grid));source_mass=np.zeros(len(A))
    root2pi=math.sqrt(2*math.pi);inverse_chi=1/chi
    for k in range(len(source)):
        i=source[k];left=lower[k];right=upper[k];pc=piece[k]
        j=min(max(pc-1,0),len(cp)-2)
        c0=cp[j];dc=cp[j+1]-c0;u0=1/c0;du=1/cp[j+1]-u0
        x0=xp[j];dx=xp[j+1]-x0;asset0=xp[j]-cp[j]
        dasset=(xp[j+1]-cp[j+1])-asset0;amin=xp[0]-cp[0]
        a0=A[i];b=base[k];qk=q[atom[k]]
        mass=_mass((left-mu)/sd,(right-mu)/sd);source_mass[i]+=qk*mass
        sum_c=0.;sum_n=0.;sum_wage=0.;sum_assets=0.
        whole=left==mu-8*sd and right==mu+8*sd
        parts=1 if whole else max(1,int(math.ceil((right-left)/(2*sd))))
        for part in range(parts):
            lo=left+part*(right-left)/parts;hi=left+(part+1)*(right-left)/parts
            mid=.5*(lo+hi);half=.5*(hi-lo);raw=0.
            local_c=0.;local_n=0.;local_wage=0.;local_assets=0.
            nn=len(static_exp) if whole else len(gx)
            for t in range(nn):
                if whole:w=b*static_exp[t];weight=static_weight[t]
                else:
                    xi=mid+half*gx[t];w=b*math.exp(xi)
                    weight=half*gw[t]*math.exp(-.5*((xi-mu)/sd)**2)/(sd*root2pi)
                power=w*w*inverse_chi;cash=a0+kappa*w
                if pc==0:
                    H=cash-amin;rad=math.sqrt(H*H+4*power)
                    c=.5*(H+rad) if H>=0 else 2*power/(rad-H)
                    n=w/(chi*c);saving=amin
                else:
                    theta=(cash-x0+power*u0)/(dx-power*du)
                    c=c0+theta*dc;n=w*inverse_chi*(u0+theta*du)
                    saving=asset0+theta*dasset
                if c<=0 or n<0:raise ValueError('Invalid compiled labor policy')
                raw+=weight;local_c+=weight*c;local_n+=weight*n
                local_wage+=weight*w*n
                local_assets+=weight*min(max(saving,grid[0]),grid[-1])
            probability=_mass((lo-mu)/sd,(hi-mu)/sd)
            scale=probability/raw if raw>0 else 0.
            sum_c+=local_c*scale;sum_n+=local_n*scale
            sum_wage+=local_wage*scale;sum_assets+=local_assets*scale
        reports[0,i]+=qk*sum_c;reports[1,i]+=qk*sum_n
        reports[2,i]+=qk*sum_wage;reports[3,i]+=qk*mass*(pc==0)
        reports[4,i]+=qk*sum_wage/wageunit
        cell=min(max(pc-1,0),len(grid)-2)
        if pc==0:lo_weight=mass
        elif pc==len(xp):lo_weight=0.
        else:lo_weight=min(max((grid[cell+1]*mass-sum_assets)/(grid[cell+1]-grid[cell]),0.),mass)
        Dend[cell]+=qk*lo_weight*D[i];Dend[cell+1]+=qk*(mass-lo_weight)*D[i]
    return reports,Dend,source_mass


class CompiledLaborAdapter(LaborAdapter):
    supports_threads=True
    forward_report_names=('c','n','wage_income','lambda','effective_labor')
    def __init__(self,nodes=16,compiled_intervals=True):
        super().__init__(nodes);self._rules={};self._local=threading.local()
        self.compiled_intervals=bool(compiled_intervals)

    def _intervals(self,A,base,xp,cp,mu,sd,eis,frisch,chi,kappa):
        if self.compiled_intervals and eis==1. and frisch==1.:
            return labor_intervals_unit(A,base,xp,cp,mu,sd,chi,kappa)
        return labor_intervals(A,base,xp,cp,mu,sd,eis,frisch,chi,kappa)

    @staticmethod
    def _key(A,base,q,xp,cp,grid,mu,sd,context):
        return tuple((np.asarray(v).ctypes.data,np.asarray(v).shape) for v in (A,base,q,xp,cp,grid))+(float(mu),float(sd),int(context.get('nodes',getattr(context.get('model'),'nodes',16))),*_parameters(context,float(context.get('eis',getattr(context.get('model'),'eis',1.)))))

    def _points(self,A,base,q,xp,cp,mu,sd,nodes,eis,context):
        chi,frisch,p,wageunit,kappa=_parameters(context,eis)
        if eis!=1. or frisch!=1. or sd==0:return super()._points(A,base,q,xp,cp,mu,sd,nodes,eis,context)
        it=self._intervals(A,base,xp,cp,mu,sd,eis,frisch,chi,kappa)
        quad=I.quadrature_on_intervals(it,mu,sd,nodes=nodes);j=quad['interval']
        wage=(it['base'][j,None]*np.exp(quad['xi'])).ravel()
        src=np.broadcast_to(it['source'][j,None],quad['xi'].shape).ravel()
        atom=np.broadcast_to(it['atom'][j,None],quad['xi'].shape).ravel()
        piece=np.broadcast_to(it['piece'][j,None],quad['xi'].shape).ravel()
        array,index,theta=_point_values(np.asarray(A)[src]+kappa*wage,wage,piece,xp,cp,chi)
        values={key:array[k] for k,key in enumerate(('c','n','a','dc_dA','dn_dA','da_dA'))}
        values.update(index=index,theta=theta,piece=piece,constrained=piece==0,wage_income=wage*values['n'])
        return dict(source=src,atom=atom,weight=quad['weight'].ravel()*np.asarray(q)[atom],wage=wage,
            values=values,n_source=len(A),wage_unit=wageunit,quadrature_shape=None)

    def _run(self,A,base,q,xp,cp,grid,mu,sd,nodes,eis,context,um,levels,transport,D=None):
        chi,frisch,p,wageunit,kappa=_parameters(context,eis)
        if eis!=1. or frisch!=1. or sd==0:
            out=super().expectation(A,base,q,xp,cp,mu,sd,nodes=nodes,eis=eis,context=context,compute_mu=um,compute_c=levels)
            L=super().transport(A,base,q,xp,cp,grid,mu,sd,context=context) if transport else None
            if D is not None:return out,L@D,float(np.max(abs(np.asarray(L.sum(axis=0)).ravel()-1)))
            return out,L
        key=(float(mu),float(sd),int(nodes))
        if key not in self._rules:
            gx,gw=roots_legendre(nodes);quad=I.quadrature_on_intervals(dict(log_left=np.array([mu-8*sd]),log_right=np.array([mu+8*sd])),mu,sd,nodes=nodes)
            self._rules[key]=(gx,gw,np.exp(quad['xi']).ravel(),quad['weight'].ravel())
        it=self._intervals(A,base,xp,cp,mu,sd,eis,frisch,chi,kappa)
        arguments=(np.asarray(A),it['base'],it['piece'],it['source'],it['atom'],it['log_left'],it['log_right'],np.asarray(q),np.asarray(xp),np.asarray(cp))
        if um and not levels and not transport:
            values=_euler_integrals(*arguments,mu,sd,chi,kappa,*self._rules[key])
            return {'mu':values},None
        if D is not None:
            values,end,mass=_direct_integrals(*arguments,np.asarray(grid),mu,sd,chi,kappa,wageunit,*self._rules[key],np.asarray(D))
            out={name:values[k] for k,name in enumerate(self.forward_report_names)}
            return out,end,float(np.max(abs(mass-I._normal_mass(-8,8))))
        v=_integrals(np.asarray(A),it['base'],it['piece'],it['source'],it['atom'],it['log_left'],it['log_right'],np.asarray(q),
            np.asarray(xp),np.asarray(cp),np.asarray(grid),mu,sd,chi,kappa,wageunit,*self._rules[key],um,levels,transport,
            np.empty(0) if D is None else np.asarray(D))
        out={}
        if um:out['mu']=v[1]
        if levels:
            for k,name in enumerate(('c','n','wage_income','dc_dA','dn_dA','da_dA','lambda','effective_labor')):out[name]=v[0][k]
        if D is not None:return out,v[5],float(np.max(abs(v[6]-I._normal_mass(-8,8))))
        L=sp.coo_matrix((v[4],(v[2],v[3])),shape=(len(grid),len(A))).tocsr() if transport else None
        return out,L

    def expectation(self,A,base,q,xp,cp,mu,sd,*,nodes=16,eis=1.,context=None,compute_mu=True,compute_c=True):
        context=context or {};m=context.get('model');grid=m.a if m is not None else xp-cp
        out,L=self._run(A,base,q,xp,cp,grid,mu,sd,nodes,eis,context,compute_mu,compute_c,compute_c and not compute_mu)
        if L is not None:self._local.cache=(self._key(A,base,q,xp,cp,grid,mu,sd,context),L,(A,base,q,xp,cp,grid))
        return out

    def transport(self,A,base,q,xp,cp,grid,mu,sd,*,context=None):
        context=context or {};m=context.get('model');old=getattr(self._local,'cache',None)
        if old is not None and self._key(A,base,q,xp,cp,grid,mu,sd,context)==old[0]:return old[1]
        return self._run(A,base,q,xp,cp,grid,mu,sd,int(context.get('nodes',getattr(m,'nodes',self.nodes))),float(context.get('eis',getattr(m,'eis',1.))),context,False,False,True)[1]

    def forward(self,A,base,q,xp,cp,grid,mu,sd,D,*,nodes,eis,context):
        return self._run(A,base,q,xp,cp,grid,mu,sd,nodes,eis,context,False,True,True,D=D)
