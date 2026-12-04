# The GE nonlinear transition paths. `HouseholdPath` simulates households along a price path; `GEAdapter.solve` solves the market-clearing path by quasi-Newton (fixed Jacobian, step halving).
from __future__ import annotations

from dataclasses import dataclass
from concurrent.futures import ThreadPoolExecutor
import time
import numpy as np
import scipy.sparse as sp
from scipy.linalg import lu_factor, lu_solve

import integration as I


@dataclass(frozen=True)
class PiecewisePolicy:
    c: np.ndarray
    x: np.ndarray


def _clipped_intervals(A, base, xp, cp, mu, sd, bounds):
    pieces = I.policy_intervals(A, base, xp, cp, mu, sd)
    if bounds is None:
        return pieces
    left, right = bounds
    pieces['log_left'] = np.maximum(pieces['log_left'], left)
    pieces['log_right'] = np.minimum(pieces['log_right'], right)
    keep = pieces['log_right'] > pieces['log_left']
    return {k:(v[keep] if isinstance(v,np.ndarray) else v) for k,v in pieces.items()}


def _expect_pieces(pieces,q,mu,sd,nodes,eis,compute_mu,compute_c):
    output={}
    if compute_c:
        output['c']=np.bincount(pieces['source'],
            weights=q[pieces['atom']]*I._conditional_consumption(pieces,mu,sd),
            minlength=pieces['n_source'])
    if compute_mu:
        quad=I.quadrature_on_intervals(pieces,mu,sd,nodes)
        j=quad['interval']
        y=pieces['base'][j,None]*np.exp(quad['xi'])
        c=pieces['c_ref'][j,None]+pieces['slope'][j,None]*(
            (pieces['A']-pieces['x_ref'])[j,None]+y)
        if np.any(c<=0):
            raise ValueError('Nonpositive consumption in transition Euler equation')
        values=(quad['weight']*c**(-1/eis)).sum(axis=1)*q[pieces['atom'][j]]
        output['mu']=np.bincount(pieces['source'][j],weights=values,minlength=pieces['n_source'])
    return output


def _transport_pieces(pieces,q,asset_grid,mu,sd):
    mass,_,mean_y=I._moments(pieces,mu,sd)
    alpha=1-pieces['slope'];ap_ref=pieces['x_ref']-pieces['c_ref']
    amean=ap_ref+alpha*(pieces['A']-pieces['x_ref']+mean_y)
    amid=ap_ref+alpha*(pieces['A']-pieces['x_ref']+
        pieces['base']*np.exp(.5*(pieces['log_left']+pieces['log_right'])))
    index=np.clip(np.searchsorted(asset_grid,amid,side='right')-1,0,len(asset_grid)-2)
    lower=np.clip((asset_grid[index+1]-amean)/(asset_grid[index+1]-asset_grid[index]),0,1)
    lower=np.where(amid<=asset_grid[0],1,np.where(amid>=asset_grid[-1],0,lower))
    weight=mass*q[pieces['atom']];source=pieces['source']
    return sp.coo_matrix((np.r_[weight*lower,weight*(1-lower)],
        (np.r_[index,index+1],np.r_[source,source])),
        shape=(len(asset_grid),pieces['n_source'])).tocsr()


class IncomeIntegration:
    def _branches(self,A,base,q,mu,sd,context):
        target=context.get('targeting')
        if target is None or not target.get('amplitude',0.):
            return [(A,base,q,None)]
        if sd<=0:
            raise NotImplementedError('Targeting adapter requires positive continuous noise')
        cutoff=float(target['income_cutoff']);amp=float(target['amplitude'])
        reference=np.asarray(context.get('baseline_base',base))
        result=[]
        for k in range(len(base)):
            cut=np.log(cutoff/reference[k]) if cutoff>0 else -np.inf
            for shift,bounds in ((amp,(mu-I.TRUNC*sd,min(cut,mu+I.TRUNC*sd))),
                                 (0.,(max(cut,mu-I.TRUNC*sd),mu+I.TRUNC*sd))):
                if bounds[1]>bounds[0]:
                    result.append((A+shift,base[k:k+1],q[k:k+1],bounds))
        return result

    def expectation(self,A,base,q,xp,cp,mu,sd,*,nodes,eis,context,
                    compute_mu=True,compute_c=True):
        if not context.get('targeting') and eis==1.:
            return I.integrate_policy(A,base,q,xp,cp,mu,sd,nodes=nodes,
                compute_mu=compute_mu,compute_c=compute_c)
        result={k:np.zeros(len(A)) for k,want in (('c',compute_c),('mu',compute_mu)) if want}
        for aa,bb,qq,bounds in self._branches(A,base,q,mu,sd,context):
            if sd==0:
                c=I._eval_policy(aa[:,None]+bb[None,:]*np.exp(mu),xp,cp)
                out={}
                if compute_c:out['c']=c@qq
                if compute_mu:
                    if np.any(c<=0):raise ValueError('Nonpositive consumption')
                    out['mu']=(c**(-1/eis))@qq
            else:
                p=_clipped_intervals(aa,bb,xp,cp,mu,sd,bounds)
                out=_expect_pieces(p,qq,mu,sd,nodes,eis,compute_mu,compute_c)
            for k in result:result[k]+=out[k]
        return result

    def transport(self,A,base,q,xp,cp,asset_grid,mu,sd,*,context):
        if not context.get('targeting'):
            return I.lottery_matrix(A,base,q,xp,cp,asset_grid,mu,sd)
        result=sp.csr_matrix((len(asset_grid),len(A)))
        extra=I._transport_breaks(xp,cp,asset_grid)
        for aa,bb,qq,bounds in self._branches(A,base,q,mu,sd,context):
            p=I.policy_intervals(aa,bb,xp,cp,mu,sd,extra_knots=extra)
            p['log_left']=np.maximum(p['log_left'],bounds[0])
            p['log_right']=np.minimum(p['log_right'],bounds[1])
            keep=p['log_right']>p['log_left']
            p={k:(v[keep] if isinstance(v,np.ndarray) else v) for k,v in p.items()}
            result=result+_transport_pieces(p,qq,asset_grid,mu,sd)
        return result

    def constrained(self,A,base,q,xbar,mu,sd,*,context):
        total=np.zeros(len(A))
        for aa,bb,qq,bounds in self._branches(A,base,q,mu,sd,context):
            if sd==0:
                total+=(aa[:,None]+bb[None,:]*np.exp(mu)<=xbar)@qq
            else:
                left,right=(mu-I.TRUNC*sd,mu+I.TRUNC*sd) if bounds is None else bounds
                gap=xbar-aa[:,None]
                logcut=np.log(np.maximum(gap,np.finfo(float).tiny)/bb[None,:])
                hi=np.minimum(logcut,right)
                mass=I._normal_mass((left-mu)/sd,(hi-mu)/sd)
                mass=np.where((gap>0)&(hi>left),mass,0.)
                total+=mass@qq
        return total


class HouseholdPath:
    def __init__(self,model,T=200,*,nodes=None,income_adapter=None,workers=1):
        self.m=model;self.T=int(T)
        if self.T<1:raise ValueError('Positive transition horizon required')
        self.nodes=int(model.nodes if nodes is None else nodes)
        self.eis=float(getattr(model,'eis',1.))
        self.delta=float(getattr(model,'delta',0.))
        self.survival=1-self.delta
        self.asset_offset=float(getattr(model,'asset_offset',0.))
        self.adapter=income_adapter or getattr(model,'income_adapter',None) or IncomeIntegration()
        self.workers=int(workers)
        if self.workers<1:raise ValueError('Positive state-worker count required')
        if self.workers>1 and not getattr(self.adapter,'supports_threads',False):
            raise ValueError('State threading requires an explicitly thread-safe integration adapter')
        self._pool=ThreadPoolExecutor(max_workers=self.workers) if self.workers>1 else None
        self.shape=(model.nb,model.nz,model.na)
        self.ss_policy=PiecewisePolicy(model.c_pts.copy(),model.x_pts.copy())
        self.D_ss=model.D.copy()
        self.birth=getattr(model,'birth',None)
        if self.birth is None:
            self.birth=np.zeros(self.shape)
            self.birth[:,:,0]=np.asarray(model.beta_weights)[:,None]*np.asarray(model.pz)[None,:]
        self.birth=np.asarray(self.birth,float).reshape(self.shape)
        self.birth=self.birth/self.birth.sum()
        self._steady_operators=None
        self.C_ss=float(model.impact()) if hasattr(model,'impact') else None
        self.A_ss=float(np.sum(model.Dend*model.a))/model.support_mass+self.asset_offset
        self.last_diagnostics={}
        self._context_paths={}

    def close(self):
        if self._pool is not None:
            self._pool.shutdown(wait=True)
            self._pool=None

    def __enter__(self):return self

    def __exit__(self,*args):self.close()

    def _map_states(self,function):
        states=[(b,z) for b in range(self.m.nb) for z in range(self.m.nz)]
        return list(map(function,states)) if self._pool is None else list(self._pool.map(function,states))

    def _state(self,value,b,z,kind='base'):
        a=np.asarray(value)
        if kind=='base':
            return a if a.ndim==1 else (a[z] if a.ndim==2 else a[b,z])
        return float(a) if a.ndim==0 else (float(a[b]) if a.ndim==1 else float(a[b,z]))

    def _path(self,value,default,name):
        if value is None:value=default
        a=np.asarray(value,float)
        if a.ndim==0:return np.full((self.T,self.m.nb,self.m.nz),float(a))
        if a.shape==(self.T,):return np.broadcast_to(a[:,None,None],(self.T,self.m.nb,self.m.nz)).copy()
        if a.shape==(self.m.nb,self.m.nz):return np.broadcast_to(a,(self.T,)+a.shape).copy()
        if a.shape==(self.T,self.m.nz):return np.broadcast_to(a[:,None,:],(self.T,self.m.nb,self.m.nz)).copy()
        if a.shape==(self.T,self.m.nb,self.m.nz):return a.copy()
        raise ValueError(f'{name}: expected scalar, T, T-by-z or T-by-beta-by-z, got {a.shape}')

    def expected(self,array):
        m=self.m
        if hasattr(m,'joint_P'):
            return (np.asarray(m.joint_P)@array.reshape(m.nb*m.nz,-1)).reshape(array.shape)
        out=np.einsum('zw,bwa->bza',m.P,array)
        if hasattr(m,'beta_transition'):
            out=np.einsum('bc,cza->bza',m.beta_transition,out)
        return out

    def exog_forward(self,array):
        m=self.m
        if hasattr(m,'joint_P'):
            return (np.asarray(m.joint_P).T@array.reshape(m.nb*m.nz,-1)).reshape(array.shape)
        out=np.einsum('bza,zw->bwa',array,m.P)
        if hasattr(m,'beta_transition'):
            out=np.einsum('bc,bza->cza',m.beta_transition,out)
        return out

    def _context(self,b,z,date,r,transfer,labor_scale,targeting=None):
        result=dict(model=self.m,beta_index=b,z_index=z,date=date,r=float(r),
            transfer=float(transfer),labor_scale=float(labor_scale),
            baseline_base=self._state(self.m.base,b,z),targeting=targeting)
        for key,(values,steady) in self._context_paths.items():
            value=values[date] if date is not None and 0<=date<self.T else steady
            result[key]=self._state(value,b,z,kind='scalar')
        return result

    def _context_is_steady(self,date):
        return all(date is None or date<0 or date>=self.T or np.array_equal(values[date],steady)
                   for values,steady in self._context_paths.values())

    def backward_step(self,next_policy,r_next,transfer_next,labor_next,eps_beta=None,
                      date=None,targeting=None):
        m=self.m;eu=np.empty(self.shape)
        def state_value(state):
            b,z=state
            rr,tt,om=float(r_next[b,z]),float(transfer_next[b,z]),float(labor_next[b,z])
            base=self._state(m.base,b,z)*om;q=self._state(m.q,b,z)
            context=self._context(b,z,date,rr,tt,om,targeting)
            v=self.adapter.expectation((1+rr)*m.a+tt,base,q,
                next_policy.x[b,z],next_policy.c[b,z],m.mu,m.sd,
                nodes=self.nodes,eis=self.eis,context=context,compute_c=False)['mu']
            return b,z,(1+rr)*v
        for b,z,value in self._map_states(state_value):eu[b,z]=value
        beta=np.asarray(m.beta,float)
        if beta.ndim==1:beta=beta[:,None]
        if eps_beta is None:eps_beta=np.zeros((m.nb,m.nz))
        denominator=beta[:,:,None]*(1+eps_beta[:,:,None])*self.survival*self.expected(eu)
        if np.any(denominator<=0):raise ValueError('Nonpositive expected marginal value')
        c=denominator**(-self.eis);x=c+m.a
        if not np.isfinite(c).all() or np.any(np.diff(x,axis=2)<=0):
            raise ValueError('Invalid endogenous cash grid along transition')
        return PiecewisePolicy(c,x)

    def policies(self,r,transfer,labor_scale,eps_beta,targeting=None):
        m=self.m
        pols=[self.ss_policy]*self.T
        rr=np.full((m.nb,m.nz),m.r);tt=np.full_like(rr,m.transfer);om=np.ones_like(rr)
        next_policy=self.ss_policy
        for t in range(self.T-1,-1,-1):
            rn,tn,on=(r[t+1],transfer[t+1],labor_scale[t+1]) if t+1<self.T else (rr,tt,om)
            target=targeting if targeting is not None and targeting.get('date',0)==t+1 else None
            steady=(next_policy is self.ss_policy and np.array_equal(rn,rr) and
                np.array_equal(tn,tt) and np.array_equal(on,om) and not np.any(eps_beta[t]) and
                target is None and self._context_is_steady(t+1))
            if not steady:
                next_policy=self.backward_step(next_policy,rn,tn,on,eps_beta[t],date=t+1,targeting=target)
            pols[t]=next_policy
        return pols

    def _operators(self,policy,r,transfer,labor_scale,date,targeting=None):
        m=self.m;reports={};lots={};mass_gap=0.
        def state_operator(state):
            b,z=state
            rr,tt,om=float(r[b,z]),float(transfer[b,z]),float(labor_scale[b,z])
            A=(1+rr)*m.a+tt;base=self._state(m.base,b,z)*om;q=self._state(m.q,b,z)
            context=self._context(b,z,date,rr,tt,om,targeting)
            out=self.adapter.expectation(A,base,q,policy.x[b,z],policy.c[b,z],m.mu,m.sd,
                nodes=self.nodes,eis=self.eis,context=context,compute_mu=False)
            if 'lambda' not in out and hasattr(self.adapter,'constrained'):
                out['lambda']=self.adapter.constrained(A,base,q,policy.x[b,z,0],m.mu,m.sd,context=context)
            L=self.adapter.transport(A,base,q,policy.x[b,z],policy.c[b,z],m.a,m.mu,m.sd,context=context)
            gap=float(np.max(np.abs(np.asarray(L.sum(axis=0)).ravel()-m.support_mass)))
            if gap>2e-10:raise RuntimeError(f'Transition lottery mass error {gap}')
            return b,z,out,L,gap
        for b,z,out,L,gap in self._map_states(state_operator):
            for key,val in out.items():
                if key not in reports:reports[key]=np.zeros(self.shape)
                reports[key][b,z]=val
            mass_gap=max(mass_gap,gap);lots[b,z]=L
        return reports,lots,mass_gap

    def steady_operators(self):
        if self._steady_operators is None:
            m=self.m;rr=np.full((m.nb,m.nz),m.r)
            self._steady_operators=self._operators(self.ss_policy,rr,np.full_like(rr,m.transfer),np.ones_like(rr),-1)
            if self.C_ss is None:self.C_ss=float(np.sum(self.D_ss*self._steady_operators[0]['c']))
        return self._steady_operators

    def _forward_direct(self,policy,D,r,transfer,labor_scale,date,targeting=None):
        m=self.m;reports={};Dend=np.empty(self.shape);mass_gap=0.
        def state_forward(state):
            b,z=state
            rr,tt,om=float(r[b,z]),float(transfer[b,z]),float(labor_scale[b,z])
            A=(1+rr)*m.a+tt;base=self._state(m.base,b,z)*om;q=self._state(m.q,b,z)
            context=self._context(b,z,date,rr,tt,om,targeting)
            out,end,gap=self.adapter.forward(A,base,q,policy.x[b,z],policy.c[b,z],
                m.a,m.mu,m.sd,D[b,z],nodes=self.nodes,eis=self.eis,context=context)
            if gap>2e-10:raise RuntimeError(f'Direct transition lottery mass error {gap}')
            return b,z,out,end,gap
        for b,z,out,end,gap in self._map_states(state_forward):
            for key,val in out.items():
                if key not in reports:reports[key]=np.zeros(self.shape)
                reports[key][b,z]=val
            Dend[b,z]=end;mass_gap=max(mass_gap,float(gap))
        return reports,Dend,mass_gap

    def run(self,*,r=None,transfer=None,labor_scale=None,eps_beta=None,
            transfer_loads=None,initial_D=None,return_distributions=False,
            return_policies=False,targeting=None,context_paths=None):
        started=time.perf_counter();m=self.m
        r=self._path(r,m.r,'r');transfer=self._path(transfer,m.transfer,'transfer')
        labor_scale=self._path(labor_scale,1.,'labor_scale');eps_beta=self._path(eps_beta,0.,'eps_beta')
        self._context_paths={}
        for key,specification in (context_paths or {}).items():
            values,steady=specification
            self._context_paths[key]=(self._path(values,steady,key),
                np.broadcast_to(np.asarray(steady,float),(m.nb,m.nz)))
        if transfer_loads is not None:
            loads=np.broadcast_to(np.asarray(transfer_loads,float),(m.nb,m.nz))
            transfer=m.transfer+(transfer-m.transfer)*loads
        if not all(np.isfinite(v).all() for v in (r,transfer,labor_scale,eps_beta)):
            raise ValueError('Nonfinite household path input')
        if np.any(r<=-1) or np.any(labor_scale<=0) or np.any(eps_beta<=-1):
            raise ValueError('Invalid gross return, income scale or discount multiplier')
        pols=self.policies(r,transfer,labor_scale,eps_beta,targeting)
        policy_seconds=time.perf_counter()-started
        D=self.D_ss.copy() if initial_D is None else np.asarray(initial_D,float).reshape(self.shape).copy()
        if D.min()<-1e-13 or abs(D.sum()-1)>1e-10:raise ValueError('Invalid initial distribution')
        results={};dpath=[];epath=[];max_mass_gap=0.;max_distribution_mass_gap=0.
        for t in range(self.T):
            target=targeting if targeting is not None and targeting.get('date',0)==t else None
            steady=(pols[t] is self.ss_policy and np.all(r[t]==m.r) and
                np.all(transfer[t]==m.transfer) and np.all(labor_scale[t]==1) and
                target is None and self._context_is_steady(t))
            Dend=None
            if not steady and hasattr(self.adapter,'forward'):
                reports,Dend,gap=self._forward_direct(pols[t],D,r[t],transfer[t],labor_scale[t],t,target)
            else:
                reports,lots,gap=self.steady_operators() if steady else self._operators(
                    pols[t],r[t],transfer[t],labor_scale[t],t,target)
            names=getattr(self.adapter,'forward_report_names',None)
            if names is not None:reports={key:value for key,value in reports.items() if key in names}
            max_mass_gap=max(max_mass_gap,gap)
            for key,array in reports.items():
                if key not in results:results[key]=np.empty(self.T)
                results[key][t]=float(np.sum(D*array))
            if Dend is None:
                Dend=np.array([[lots[b,z]@D[b,z] for z in range(m.nz)] for b in range(m.nb)])
            if return_distributions:dpath.append(D.copy());epath.append(Dend.copy())
            if 'A' not in results:results['A']=np.empty(self.T)
            results['A'][t]=float(np.sum(Dend*m.a))/m.support_mass+self.asset_offset
            nextD=Dend/m.support_mass
            if self.delta:nextD=self.survival*nextD+self.delta*self.birth*float(D.sum())
            D=self.exog_forward(nextD)
            max_distribution_mass_gap=max(max_distribution_mass_gap,abs(float(D.sum())-1))
        if max_distribution_mass_gap>2e-10:raise RuntimeError('Transition distribution lost mass')
        results['C']=results.pop('c')
        if 'lambda' in results:results['Lambda']=results.pop('lambda')
        diagnostics=dict(T=self.T,nodes=self.nodes,interpolation='linear',
            state_workers=self.workers,
            method='backward all-knot continuous-noise EGM; exact integrated Young transport',
            maximum_lottery_mass_gap=max_mass_gap,maximum_distribution_mass_gap=max_distribution_mass_gap,
            seconds_backward=policy_seconds,seconds=time.perf_counter()-started)
        self.last_diagnostics=diagnostics;results['diagnostics']=diagnostics
        if return_distributions:results.update(D=np.array(dpath),Dend=np.array(epath),D_terminal=D)
        if return_policies:results['policies']=pols
        return results

    def one_shot(self,delta,*,loads=None,targeting=None,**kwargs):
        transfer=np.full(self.T,self.m.transfer)
        if targeting is None:transfer[0]+=float(delta)
        else:
            targeting={**targeting,'date':0,'amplitude':float(delta)/float(targeting['recipient_share'])}
        return self.run(transfer=transfer,transfer_loads=loads,targeting=targeting,**kwargs)


class GEAdapter:
    def __init__(self,household,parameters=None):
        self.hh=household;self.T=household.T;self.m=household.m
        p=dict(Y_ss=float(getattr(self.m,'Y_ss',1.)),tau=.274,kappa=.01,phi_pi=1.5,rho_fiscal=8.,
            frisch=1.,eis=1.,bond_type='real',monetary_policy='taylor',
            debt_mode='fiscal_rule',nominal_rigidity='sticky_wages',wage_setting='union')
        p.update(parameters or {});self.p=p
        p.setdefault('endogenous_labor',bool(getattr(self.m,'labor',False)))
        self.Y_ss=float(p['Y_ss']);self.B_ss=household.A_ss;self.r_ss=float(self.m.r)
        self.Tr_ss=float(self.m.transfer);self.G_ss=p['tau']*self.Y_ss-self.r_ss*self.B_ss-self.Tr_ss
        self.C_ss=self.Y_ss-self.G_ss
        self.beta_pc=float(p.get('beta_pc',np.mean(self.m.beta)))
        self.vscale=float(p.get('vscale',(1-p['tau'])*self.C_ss**(-1/p['eis'])/self.Y_ss**(1/p['frisch'])))
        self.chi=float(p.get('chi',self.vscale))
        self.unknowns=['Y','pi']+([] if p['debt_mode']=='fixed' else ['B'])
        if p['nominal_rigidity']=='sticky_prices':self.unknowns.append('W')
        if p['wage_setting']=='household' and not p.get('endogenous_labor',False):
            raise ValueError('Household labor closure requires its explicit endogenous-labor integration adapter')
        self.U_ss=np.concatenate([np.full(self.T,{'Y':self.Y_ss,'pi':0.,'B':self.B_ss,'W':1.}[k]) for k in self.unknowns])
        self._jacobian_source=None
        self._jacobian_cache=None

    def _series(self,shocks,key):
        value=np.asarray(shocks.get(key,0.))
        return np.full(self.T,value.item()) if value.ndim==0 else value.reshape(self.T)

    def unpack(self,U):
        U=np.asarray(U).reshape(len(self.unknowns),self.T)
        d={k:U[i] for i,k in enumerate(self.unknowns)}
        d.setdefault('B',np.full(self.T,self.B_ss));d.setdefault('W',np.ones(self.T))
        return d

    def inputs(self,U,shocks):
        p=self.p;v=self.unpack(U);Y,pi,B,W=(v[k] for k in ('Y','pi','B','W'))
        tau=p['tau']+self._series(shocks,'tau');Z=1+self._series(shocks,'tfp')
        G=self.G_ss+self._series(shocks,'G');N=Y/Z
        if np.any(np.real(Y)<=0) or np.any(np.real(Z)<=0):raise ValueError('Nonpositive output or productivity')
        if p['monetary_policy']=='fixed_real':
            rante=np.full(self.T,self.r_ss);i=(1+rante)*(1+np.r_[pi[1:],0.])-1
        else:
            i=np.full(self.T,self.r_ss)+self._series(shocks,'monetary')
            if p['monetary_policy']=='taylor':i=i+p['phi_pi']*pi
            rante=(1+i)/(1+np.r_[pi[1:],0.])-1
        if p['bond_type']=='nominal':rpost=(1+np.r_[self.r_ss,i[:-1]])/(1+pi)-1
        else:rpost=np.r_[self.r_ss,rante[:-1]]
        Blag=np.r_[self.B_ss,B[:-1]]
        if p['debt_mode']=='fixed':
            Tr=tau*Y-G-rpost*self.B_ss
        else:
            Tr=self.Tr_ss-p['rho_fiscal']*self.r_ss*(Blag-self.B_ss)+self._series(shocks,'fiscal')
        labor_scale=(1-tau)*Y/((1-p['tau'])*self.Y_ss)
        if p.get('endogenous_labor',False):
            labor_scale=(1-tau)*W/(1-p['tau'])
        dividend_income=(1-tau)*(1-W)*Y
        aggregate_Tr=Tr.copy()
        target=shocks.get('targeting')
        if target is not None:
            target=dict(target);date=int(target.get('date',0));amp=self._series(shocks,'fiscal')[date]
            Tr=Tr.copy();Tr[date]-=amp
            target['amplitude']=amp/float(target['recipient_share'])
        return dict(Y=Y,pi=pi,B=B,W=W,tau=tau,Z=Z,G=G,N=N,i=i,r_ante=rante,
            r=rpost,Tr=Tr,Blag=Blag,labor_scale=labor_scale,targeting=target,
            eps_beta=self._series(shocks,'beta'),dividend_income=dividend_income,
            Tr_aggregate=aggregate_Tr)

    def _macro_targets(self,v,shocks,labor_supply=None):
        p=self.p;pi=v['pi'];lead=np.r_[pi[1:],0.]
        if p['nominal_rigidity']=='sticky_prices':
            pc=p['kappa']*(v['W']-1)+self.beta_pc*lead-pi
            if p.get('endogenous_labor',False):
                if labor_supply is None:raise ValueError('Labor-supply path required')
                labor=labor_supply-v['N']
            else:labor=self.chi*v['N']**(1/p['frisch'])-(1-v['tau'])*v['W']*(v['Y']-v['G'])**(-1/p['eis'])
        else:
            wedge=self.vscale*v['N']**(1/p['frisch'])-(1-v['tau'])*(v['Y']-v['G'])**(-1/p['eis'])
            pc=p['kappa']*wedge+self.beta_pc*lead-pi
            labor=None
        res=[pc]
        if p['debt_mode']!='fixed':
            aggregate_Tr=self.Tr_ss-p['rho_fiscal']*self.r_ss*(v['Blag']-self.B_ss)+self._series(shocks,'fiscal')
            res.append((1+v['r'])*v['Blag']+v['G']+aggregate_Tr-v['tau']*v['Y']-v['B'])
        if labor is not None:res.append(labor)
        return res

    def residual(self,U,shocks=None,return_paths=False):
        shocks={} if shocks is None else shocks;v=self.inputs(U,shocks);p=self.p
        contexts=None
        if p.get('endogenous_labor',False):
            contexts={
                'wage_scale':((1-v['tau'])*v['W']/((1-p['tau'])),1.),
                'dividend_income':((1-v['tau'])*(1-v['W'])*v['Y'],0.),
                'N':(v['N'],self.Y_ss)}
        out=self.hh.run(r=v['r'],transfer=v['Tr'],labor_scale=v['labor_scale'],
            eps_beta=v['eps_beta'],targeting=v['targeting'],context_paths=contexts)
        C,A=out['C'],out['A'];asset=A-v['B']
        residual=np.concatenate([asset]+self._macro_targets(v,shocks,out.get('effective_labor',out.get('n'))))
        if not np.isfinite(residual).all():raise ValueError('Nonfinite GE residual')
        if return_paths:return residual,{**v,**out,'asset_mkt':asset,'goods_mkt':C+v['G']-v['Y']}
        return residual

    @staticmethod
    def _hh_key(key):
        return {'transfer':'Tr','labor_scale':'labor_scale','r':'r','eps_beta':'eps_beta',
            'dividend_income':'dividend_income'}[key]

    def _hh_linear(self,Jhh,v):
        default={'r':self.r_ss,'transfer':self.Tr_ss,'labor_scale':1.,'eps_beta':0.,'dividend_income':0.}
        out={}
        for output,inputs in Jhh.items():
            if output=='metadata' or not isinstance(inputs,dict):continue
            total=np.zeros(self.T,dtype=np.result_type(*[np.asarray(x).dtype for x in v.values() if isinstance(x,np.ndarray)]))
            for key,matrix in inputs.items():
                if key not in default:continue
                total+=np.asarray(matrix)@(v[self._hh_key(key)]-default[key])
            out[output]=total
        return out

    def jacobian(self,Jhh):
        if Jhh is self._jacobian_source:return self._jacobian_cache
        columns=[];h=1e-25
        for j in range(len(self.U_ss)):
            U=self.U_ss.astype(complex);U[j]+=1j*h
            v=self.inputs(U,{})
            hh=self._hh_linear(Jhh,v)
            column=np.concatenate([hh['A']-v['B']]+self._macro_targets(v,{},hh.get('effective_labor',hh.get('n'))))
            columns.append(np.imag(column)/h)
        self._jacobian_source=Jhh
        self._jacobian_cache=np.column_stack(columns)
        return self._jacobian_cache

    def linear_solution(self,shocks,Jhh,*,household_shock_derivatives=None):
        if shocks.get('targeting') is not None and household_shock_derivatives is None:
            raise ValueError('Targeted linear response requires targeted household derivatives per unit model transfer')
        J=self.jacobian(Jhh);h=1e-25
        complex_shocks={key:1j*h*np.asarray(value) for key,value in shocks.items() if key!='targeting'}
        if 'targeting' in shocks:complex_shocks['targeting']=shocks['targeting']
        v=self.inputs(self.U_ss,complex_shocks);hh=self._hh_linear(Jhh,v)
        direct={}
        if household_shock_derivatives is not None:
            date=int(shocks.get('targeting',{}).get('date',0));amplitude=self._series(shocks,'fiscal')[date]
            direct={key:amplitude*np.asarray(value) for key,value in household_shock_derivatives.items()}
            for key,value in direct.items():hh[key]=hh.get(key,0)+1j*h*value
        forcing=np.imag(np.concatenate([hh['A']-v['B']]+self._macro_targets(v,complex_shocks,hh.get('effective_labor',hh.get('n')))))/h
        dev=np.linalg.solve(J,-forcing);U=self.U_ss+dev
        v=self.inputs(self.U_ss.astype(complex)+1j*h*dev,complex_shocks)
        paths={key:np.imag(value)/h for key,value in v.items() if isinstance(value,np.ndarray)}
        hh=self._hh_linear(Jhh,v)
        for key,value in direct.items():hh[key]=hh.get(key,0)+1j*h*value
        paths.update({key:np.imag(value)/h for key,value in hh.items()})
        if 'lambda' in paths:paths['Lambda']=paths.pop('lambda')
        return dict(U=U,U_deviation=dev,path_deviations=paths,jacobian=J,
            linear_target_residual=float(np.max(np.abs(J@dev+forcing))))

    def solve(self,shocks=None,*,jacobians=None,initial_guess=None,tol=1e-8,maxit=60,
              verbose=True,broyden=False):
        if jacobians is None:raise ValueError('Supply an analytic/fake-news GE Jacobian; full-path column differences are disabled')
        jac=np.asarray(jacobians,float)
        if jac.shape!=(len(self.U_ss),len(self.U_ss)):raise ValueError('GE Jacobian shape mismatch')
        lu=lu_factor(jac);U=self.U_ss.copy() if initial_guess is None else np.asarray(initial_guess,float).copy()
        history=[];started=time.perf_counter();evaluations=1;updates=0;resets=0
        inverse=lu_solve(lu,np.eye(len(U))) if broyden else None
        original_inverse=inverse.copy() if broyden else None
        residual,current_paths=self.residual(U,shocks,return_paths=True)
        for iteration in range(maxit+1):
            error=float(np.max(np.abs(residual)));history.append(error)
            if verbose:print(f'[GE] {iteration}: residual={error:.9g}, seconds={time.perf_counter()-started:.2f}',flush=True)
            if error<=tol:
                return dict(U=U,paths=current_paths,residual=error,
                    iterations=iteration,history=history,seconds=time.perf_counter()-started,
                    method='safeguarded inverse Broyden' if broyden else 'fixed-Jacobian quasi-Newton',
                    residual_evaluations=evaluations,broyden_updates=updates,broyden_resets=resets,
                    final_residual_source='fresh exact nonlinear evaluation at the accepted final iterate')
            if iteration==maxit:break
            accepted=False
            for attempt in range(2 if broyden else 1):
                step=-(inverse@residual) if broyden else lu_solve(lu,-residual)
                for power in range(15):
                    trial=U+(.5**power)*step
                    evaluations+=1
                    try:new,paths=self.residual(trial,shocks,return_paths=True)
                    except (ValueError,RuntimeError,FloatingPointError):continue
                    if np.max(np.abs(new))<error:
                        accepted=True;break
                if accepted:break
                if broyden:inverse=original_inverse.copy();resets+=1
            if not accepted:raise RuntimeError(f'GE line search stalled at residual {error}')
            if broyden:
                displacement=trial-U;change=new-residual
                mapped=inverse@change
                denominator=float(displacement@mapped)
                scale=float(np.linalg.norm(displacement)*np.linalg.norm(mapped))
                if np.isfinite(denominator) and abs(denominator)>max(1e-30,1e-12*scale):
                    correction=np.outer(displacement-mapped,displacement@inverse)/denominator
                    size=float(np.linalg.norm(correction,ord=np.inf))
                    if np.isfinite(correction).all() and size<=10*max(1.,float(np.linalg.norm(inverse,ord=np.inf))):
                        inverse+=correction;updates+=1
                    else:inverse=original_inverse.copy();resets+=1
                else:inverse=original_inverse.copy();resets+=1
            U=trial;residual=new;current_paths=paths
        raise RuntimeError(f'GE failed to converge: {history[-1]}')
