# The PE robustness scenarios (other income processes, stochastic β, mortality, labor supply, …), solved from the baseline as warm start.
from __future__ import annotations
import argparse
import hashlib
import json
import os
from pathlib import Path
from types import SimpleNamespace
import time

for _key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ.setdefault(_key,'1')
import numpy as np
import scipy.sparse as sp
from scipy.sparse.csgraph import connected_components
from scipy.sparse.linalg import LinearOperator,gmres,splu
from scipy.special import ndtr

import integration as I
from model_setup import (CALIBRATION_DIR,N_BETA,TRANSFER,beta_upper_bound,load_main_inputs,model_inputs,
                                 quarterly_rate,refine_source_grid,source_asset_grid)
from transition_paths import HouseholdPath,IncomeIntegration,PiecewisePolicy

WORK=Path(__file__).resolve().parents[1]
SCENARIO_KEYS=('baseline','repA1','repA4','stochbeta','mort','halftr','ndl','ars','labor')


def _hash(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _jsonable(value):
    if isinstance(value,np.ndarray):return value.tolist()
    if isinstance(value,np.generic):return value.item()
    if isinstance(value,Path):return str(value)
    if isinstance(value,dict):return {str(k):_jsonable(v) for k,v in value.items()}
    if isinstance(value,(tuple,list)):return [_jsonable(v) for v in value]
    return value


CALIBRATIONS=CALIBRATION_DIR/'scenario_calibrations.json'
LABELS={'repA1':'No $\\beta$ heterog., A/Y=1','repA4':'No $\\beta$ heterog., A/Y=4','stochbeta':'Stochastic $\\beta$',
        'mort':'Finite lives','halftr':'Lower transfers','ndl':'Natural debt limit','ars':'ARS',
        'labor':'Endogenous labor supply'}
REP_ASSET_BOUND=7000.
SCENARIO_SPECS=dict(
    repA1=dict(n_beta=1),
    repA4=dict(n_beta=1),
    stochbeta=dict(beta_rho=.99,beta_exante_only=False),
    mort=dict(delta=1-.98**.25),
    halftr=dict(transfer=TRANSFER/2),
    ndl=dict(income='kv_ndl',ndl_alpha=.001,transfer=0.),
    ars=dict(income='KV'),
    labor=dict(labor=True,frisch=1.))


def scenario_record(work,key,theta):
    spec=dict(income='kv',ndl_alpha=0.,n_beta=N_BETA,beta_rho=0.,beta_exante_only=True,delta=0.,
              transfer=TRANSFER,labor=False)
    spec.update(SCENARIO_SPECS[key])
    r=quarterly_rate();beta_max=beta_upper_bound(r,spec['delta']);theta=np.asarray(theta,float)
    sd=float(theta[1]) if spec['n_beta']>1 else 0.
    psi=np.sqrt(spec['n_beta']-1.)
    grid=np.clip(float(theta[0])+sd*np.linspace(-psi,psi,spec['n_beta']),1e-4,beta_max)
    record=dict(key=key,label=LABELS[key],income=spec['income'],ndl_alpha=spec['ndl_alpha'],
        beta_mean=float(theta[0]),beta_sd=sd,beta_rho=spec['beta_rho'],n_beta=spec['n_beta'],
        beta_exante_only=spec['beta_exante_only'],beta_max=beta_max,beta_grid=grid.tolist(),
        r=r,transfer=spec['transfer'],delta=spec['delta'],labor=spec['labor'])
    if spec['labor']:record.update(chi=float(theta[2]),frisch=spec['frisch'])
    return record


def _scenario_calibration(work,key):
    path=work/CALIBRATIONS
    records=json.loads(path.read_text(encoding='utf-8')) if path.exists() else {}
    if key not in records:raise KeyError(f'{key} is missing from {path}; run calibration.py --keys {key}')
    return path,records[key]


def _income_chain(work,main,record):
    if record['income']=='KV':
        import income_process_utils as ipu
        folder=work/'inputs/KV_process'
        return ipu.load_KV_income_process(str(folder/'ymarkov_combined.txt'),str(folder/'ygrid_combined.txt'))
    if record['income'] not in ('kv','kv_ndl'):raise ValueError('Unknown scenario income process: '+str(record['income']))
    q=np.asarray(main['q']);Pi=np.kron(np.asarray(main['P']),np.tile(q,(q.size,1)));pi=np.kron(main['pz'],q)
    e=np.outer(main['zlev'],np.exp(main['eps'])).ravel();e=e/(pi@e)
    if record['income']=='kv_ndl':
        alpha=float(record['ndl_alpha']);n=len(pi)
        P2=np.zeros((n+1,n+1));P2[:,0]=alpha;P2[0,1:]=(1-alpha)*pi;P2[1:,1:]=(1-alpha)*Pi
        return P2,np.r_[alpha,(1-alpha)*pi],np.r_[0.,e]
    return Pi,pi,e


def _scenario_chain(work,main,record):
    import income_process_utils as ipu
    Pe,pe,e=_income_chain(work,main,record)
    beta=np.asarray(record['beta_grid'],float);nb=beta.size
    if record['beta_exante_only'] or nb==1:Pb,pb=np.eye(nb),np.full(nb,1/nb)
    else:
        rho=float(record['beta_rho'])
        Pb=ipu.rouwenhorst(nb,rho,float(record['beta_sd'])*np.sqrt(1-rho**2))[1];pb=ipu.invariant_dist(Pb)
    return dict(y_lab=float(main['aftertax_income'])*np.kron(np.ones(nb),e),Pi=np.kron(Pb,Pe),
                pi0=np.kron(pb,pe),beta=np.kron(beta,np.ones(pe.size))),nb


def _compress_chain(chain,nb):
    y,Pi,pi,beta=[np.asarray(chain[k],float) for k in ('y_lab','Pi','pi0','beta')]
    pi=pi/pi.sum();Pi=Pi/Pi.sum(axis=1,keepdims=True)
    if len(y)%nb:raise ValueError('Scenario chain beta-state shape is inconsistent')
    ne=len(y)//nb
    groups=[];per_beta=[]
    for b in range(nb):
        lookup={};local=[]
        for i in range(b*ne,(b+1)*ne):
            signature=np.round(Pi[i],13).tobytes()
            if signature not in lookup:
                lookup[signature]=len(local);local.append([])
            local[lookup[signature]].append(i)
        groups.extend(local);per_beta.append(len(local))
    if len(set(per_beta))!=1:raise ValueError('Different numbers of persistent states across beta labels')
    nz=per_beta[0];ns=nb*nz;nk=max(map(len,groups))
    base=np.zeros((nb,nz,nk));q=np.zeros_like(base)
    pi_state=np.array([pi[g].sum() for g in groups]);compressed=np.zeros((ns,ns))
    beta_state=np.empty((nb,nz));reconstructed=np.zeros_like(Pi)
    for s,g in enumerate(groups):
        b,z=divmod(s,nz);order=np.argsort(y[g],kind='stable');g=np.asarray(g)[order]
        groups[s]=g
        beta_state[b,z]=beta[g[0]]
        if not np.allclose(beta[g],beta_state[b,z],rtol=0,atol=2e-13):raise ValueError('Current preference changes within iid atom group')
        if pi_state[s]<=0:raise ValueError('Zero source mass for a compressed state')
        base[b,z,:len(g)]=y[g];q[b,z,:len(g)]=pi[g]/pi_state[s]
    for s,g in enumerate(groups):
        for t,h in enumerate(groups):
            compressed[s,t]=Pi[g[0],h].sum()
            reconstructed[np.ix_(g,h)]=compressed[s,t]*q.reshape(ns,nk)[t,:len(h)][None,:]
    error=float(np.max(abs(Pi-reconstructed)))
    if error>2e-11:raise ValueError(f'Income chain is not conditionally iid: reconstruction error {error}')
    base=np.where(q==0,1.,base)
    return dict(beta=beta_state,beta_weights=pi_state.reshape(nb,nz).sum(axis=1),
        joint_P=compressed,P=compressed[:nz,:nz],pz=pi_state.reshape(nb,nz).sum(axis=0),
        base=base,q=q,state_mass=pi_state.reshape(nb,nz),
        source_chain_groups=[g.tolist() for g in groups],
        compression_error=error,source_atom_counts=[len(g) for g in groups])


def load_scenario_inputs(work,key,n_a=800,record=None):
    work=Path(work).resolve()
    if key=='baseline':
        main=load_main_inputs(work,n_a=n_a)
        main.update(key=key,label='Baseline',labor=False,state_mass=main['beta_weights'][:,None]*main['pz'][None,:])
        return main
    main=model_inputs(work,n_a=n_a)
    path=None
    if record is None:path,record=_scenario_calibration(work,key)
    sources=dict(main['sources']);hashes=dict(main['source_hashes'])
    if path is not None:sources['scenario_calibrations']=str(path);hashes['scenario_calibrations']=_hash(path)
    common=dict(key=key,label=LABELS[key],beta_mean=float(record['beta_mean']),beta_sd=float(record['beta_sd']),
        r=float(record['r']),transfer=float(record['transfer']),delta=float(record['delta']),eis=1.,
        scenario_calibration=record,calibration='scenario calibration on the linear-noise model',
        sources=sources,source_hashes=hashes)
    if record.get('labor'):
        beta=np.asarray(record['beta_grid'],float)
        result=dict(main);result.update(common)
        result.update(labor=True,beta=beta,beta_weights=np.full(len(beta),1/len(beta)),
            chi=float(record['chi']),frisch=float(record['frisch']),
            state_mass=np.full(len(beta),1/len(beta))[:,None]*main['pz'][None,:],
            labor_interpolation='linear c and n in each wage-specific endogenous nonlabor-cash grid')
    else:
        chain,nb=_scenario_chain(work,main,record)
        result=dict(main);result.update(_compress_chain(chain,nb));result.update(common)
        result.update(labor=False,asset_offset=0.)
        if key in ('repA1','repA4'):
            result['a']=refine_source_grid(source_asset_grid(max_a=REP_ASSET_BOUND),n_a)
            result['case_asset_bound']=REP_ASSET_BOUND
        result['noise_convention']='continuous multiplicative xi added once to the chain original atoms; mean=-sigma^2/2; exact zero income remains zero'
    result.pop('warm_c_pts',None)
    h=hashlib.sha256()
    for name in ('a','beta','base','q','P','state_mass','joint_P'):
        if name in result:h.update(np.ascontiguousarray(result[name],dtype=float).tobytes())
    h.update(json.dumps({k:result.get(k) for k in ('r','transfer','delta','eis','chi','frisch','key')},sort_keys=True).encode())
    result['fingerprint']=h.hexdigest()
    return result


class ZeroIncomeIntegration(IncomeIntegration):
    supports_threads=True
    def __init__(self):
        from integration_compiled import CompiledIncomeIntegration
        self.positive=CompiledIncomeIntegration()

    @staticmethod
    def _split(base,q):
        base,q=np.asarray(base),np.asarray(q)
        if np.all((base>0)&(q>0)):return base,q,0.
        positive=(base>0)&(q>0);zero=float(q[(base==0)&(q>0)].sum())
        return base[positive],q[positive],zero

    def expectation(self,A,base,q,xp,cp,mu,sd,*,nodes,eis,context,compute_mu=True,compute_c=True):
        base,q,zero=self._split(base,q);result={}
        if len(base):result=self.positive.expectation(A,base,q,xp,cp,mu,sd,nodes=nodes,eis=eis,context=context,compute_mu=compute_mu,compute_c=compute_c)
        mass=1. if sd==0 else float(ndtr(8)-ndtr(-8))
        if zero:
            target=context.get('targeting');shift=0.
            if target and target.get('income_cutoff',0)>0:shift=float(target.get('amplitude',0))
            c=I._eval_policy(np.asarray(A)+shift,xp,cp)
            if np.any(c<0):raise ValueError('Infeasible consumption in true zero-income state')
            if compute_c:result['c']=result.get('c',0)+zero*mass*c
            if compute_mu:
                with np.errstate(divide='ignore'):uc=np.minimum(c**(-1/eis),1.0e16)
                result['mu']=result.get('mu',0)+zero*mass*uc
        return result

    def transport(self,A,base,q,xp,cp,asset_grid,mu,sd,*,context):
        base,q,zero=self._split(base,q);n=len(A)
        L=self.positive.transport(A,base,q,xp,cp,asset_grid,mu,sd,context=context) if len(base) else sp.csr_matrix((len(asset_grid),n))
        if zero:
            target=context.get('targeting');shift=float(target.get('amplitude',0)) if target and target.get('income_cutoff',0)>0 else 0.
            cash=np.asarray(A)+shift;saving=np.clip(cash-I._eval_policy(cash,xp,cp),asset_grid[0],asset_grid[-1])
            upper=np.clip(np.searchsorted(asset_grid,saving,side='right'),1,len(asset_grid)-1);lower=upper-1
            frac=(saving-asset_grid[lower])/(asset_grid[upper]-asset_grid[lower])
            mass=zero*(1. if sd==0 else ndtr(8)-ndtr(-8));src=np.arange(n)
            L=L+sp.coo_matrix((np.r_[mass*(1-frac),mass*frac],(np.r_[lower,upper],np.r_[src,src])),shape=L.shape).tocsr()
        return L

    def constrained(self,A,base,q,xbar,mu,sd,*,context):
        base,q,zero=self._split(base,q)
        out=super().constrained(A,base,q,xbar,mu,sd,context=context) if len(base) else np.zeros(len(A))
        if zero:
            target=context.get('targeting');shift=float(target.get('amplitude',0)) if target and target.get('income_cutoff',0)>0 else 0.
            out+=zero*(1. if sd==0 else ndtr(8)-ndtr(-8))*(np.asarray(A)+shift<=xbar)
        return out

    def forward(self,A,base,q,xp,cp,grid,mu,sd,D,*,nodes,eis,context):
        bb,qq,zero=self._split(base,q)
        if not zero:return self.positive.forward(A,bb,qq,xp,cp,grid,mu,sd,D,nodes=nodes,eis=eis,context=context)
        if len(bb):
            reports,end,_=self.positive.forward(A,bb,qq,xp,cp,grid,mu,sd,D,nodes=nodes,eis=eis,context=context)
        else:reports={'c':np.zeros(len(A)),'lambda':np.zeros(len(A))};end=np.zeros(len(grid))
        target=context.get('targeting');shift=float(target.get('amplitude',0)) if target and target.get('income_cutoff',0)>0 else 0.
        cash=np.asarray(A)+shift;c=I._eval_policy(cash,xp,cp)
        if np.any(c<0):raise ValueError('Infeasible deterministic zero-income consumption')
        mass=zero*(1. if sd==0 else ndtr(8)-ndtr(-8))
        reports['c']+=mass*c;reports['lambda']+=mass*(cash<=xp[0])
        saving=np.clip(cash-c,grid[0],grid[-1]);upper=np.clip(np.searchsorted(grid,saving,side='right'),1,len(grid)-1);lower=upper-1
        frac=(saving-grid[lower])/(grid[upper]-grid[lower]);weighted=mass*np.asarray(D)
        end+=np.bincount(np.r_[lower,upper],weights=np.r_[weighted*(1-frac),weighted*frac],minlength=len(grid))
        return reports,end,abs(float(np.sum(qq))+zero-1)*(1. if sd==0 else ndtr(8)-ndtr(-8))


class ScenarioModel:
    interpolation='linear'
    def __init__(self,inputs,sigma=.005,nodes=16):
        self.inputs=dict(inputs)
        for key,value in inputs.items():
            if key not in ('warm_c_pts',):setattr(self,key,value.copy() if isinstance(value,np.ndarray) else value)
        self.a=np.asarray(inputs['a'],float);self.beta=np.asarray(inputs['beta'],float)
        self.beta_weights=np.asarray(inputs['beta_weights'],float)
        self.nb=len(self.beta_weights);self.nz=np.asarray(inputs['base']).shape[-2]
        self.na=len(self.a);self.nk=np.asarray(inputs['base']).shape[-1]
        self.sd=float(sigma);self.mu=-.5*self.sd**2;self.nodes=int(nodes)
        self.support_mass=1. if self.sd==0 else float(ndtr(8)-ndtr(-8))
        self.eis=float(inputs.get('eis',1.));self.delta=float(inputs.get('delta',0.));self.labor=bool(inputs.get('labor',False))
        self.asset_offset=float(inputs.get('asset_offset',0.));self.annual_gdp=float(inputs.get('annual_gdp',4.))
        self.input_fingerprint=inputs.get('fingerprint','');self.diagnostics={}
        self.state_mass=np.asarray(inputs.get('state_mass',self.beta_weights[:,None]*self.pz[None,:]),float)
        self.birth=np.zeros((self.nb,self.nz,self.na));self.birth[:,:,0]=self.state_mass
        self.D=self.birth.copy();self.Dend=self.D*self.support_mass
        if self.labor:
            from labor import LaborAdapter
            self.income_adapter=LaborAdapter(nodes=self.nodes)
        else:self.income_adapter=ZeroIncomeIntegration()
        seed=.05*((1+self.r)*self.a[None,None,:]+max(self.transfer,0)+1)
        seed=np.broadcast_to(seed,(self.nb,self.nz,self.na)).copy()
        self.zero_income_boundary=(not self.labor and self.transfer==0 and np.any((np.asarray(self.base)==0)&(np.asarray(self.q)>0)))
        self.marginal_utility_cap=1.0e16 if self.zero_income_boundary else None
        self.zero_first_node=False
        self.set_policy(inputs.get('warm_c_pts',seed))

    def set_policy(self,c):
        c=np.asarray(c,float).reshape(self.nb,self.nz,self.na).copy()
        if self.zero_first_node:c[:,:,0]=0.
        if not np.isfinite(c).all() or np.any(c<0) or np.any(c[:,:,1:]<=0):raise ValueError('Invalid generic consumption knots')
        x=c+self.a
        if np.any(np.diff(x,axis=2)<=0):raise ValueError('Nonmonotone endogenous grid')
        self.c_pts,self.x_pts=c,x

    def household(self,T=1,workers=1):
        ns=SimpleNamespace(**{k:v for k,v in vars(self).items() if not k.startswith('_') and k!='inputs'})
        return HouseholdPath(ns,T=T,income_adapter=self.income_adapter,workers=workers)

    def egm_map(self,c,nodes=None):
        self.set_policy(c);hh=self.household(1)
        if nodes is not None:hh.nodes=int(nodes)
        shape=(self.nb,self.nz)
        return hh.backward_step(PiecewisePolicy(self.c_pts,self.x_pts),np.full(shape,self.r),np.full(shape,self.transfer),np.ones(shape)).c

    def _matrices(self):
        hh=self.household(1);matrices=[];A=(1+self.r)*self.a+self.transfer
        for b in range(self.nb):
            for z in range(self.nz):
                base,q=hh._state(self.base,b,z),hh._state(self.q,b,z)
                xp,cp=self.x_pts[b,z],self.c_pts[b,z]
                if self.labor:
                    context=hh._context(b,z,None,self.r,self.transfer,1.)
                    points=self.income_adapter._points(A,base,q,xp,cp,self.mu,self.sd,self.nodes,self.eis,context)
                    val=points['values'];source=points['source'].ravel();weight=points['weight'].ravel()
                    index=val['index'].ravel();theta=val['theta'].ravel();c=val['c'].ravel()
                    wage=points['wage'].ravel();slope=val['dc_dA'].ravel();keep=~val['constrained'].ravel()
                    p=self.frisch/self.eis;D=wage**(1+self.frisch)/self.chi**self.frisch
                    left_factor=1-slope*(1+p*D*cp[index]**(-p-1))
                    right_factor=1-slope*(1+p*D*cp[index+1]**(-p-1))
                else:
                    pos=(base>0)&(q>0);bb,qq=base[pos],q[pos]
                    rows=[];weights=[];cash=[]
                    if len(bb):
                        if self.sd>0:
                            pieces=I.policy_intervals(A,bb,xp,cp,self.mu,self.sd)
                            quad=I.quadrature_on_intervals(pieces,self.mu,self.sd,nodes=self.nodes);j=quad['interval']
                            xx=A[pieces['source'][j],None]+pieces['base'][j,None]*np.exp(quad['xi'])
                            rows.append(np.broadcast_to(pieces['source'][j,None],xx.shape).ravel());cash.append(xx.ravel())
                            weights.append((quad['weight']*qq[pieces['atom'][j,None]]).ravel())
                        else:
                            xx=A[:,None]+bb[None,:];rows.append(np.repeat(np.arange(self.na),len(bb)));cash.append(xx.ravel());weights.append(np.tile(qq,self.na))
                    zero=float(q[(base==0)&(q>0)].sum())
                    if zero:rows.append(np.arange(self.na));cash.append(A);weights.append(np.full(self.na,zero*self.support_mass))
                    source=np.concatenate(rows);weight=np.concatenate(weights);xx=np.concatenate(cash)
                    slope,xref,cref=I._policy_coefficients(xx,xp,cp);c=cref+slope*(xx-xref)
                    index=np.clip(np.searchsorted(xp,xx,side='right')-1,0,self.na-2)
                    theta=(xx-xp[index])/(xp[index+1]-xp[index]);keep=(xx>=xp[0])&(c>0)
                    left_factor=right_factor=1-slope
                source,index,theta,c,weight,left_factor,right_factor=[np.asarray(v)[keep] for v in (source,index,theta,c,weight,left_factor,right_factor)]
                if self.zero_first_node:
                    good=source!=0;source,index,theta,c,weight,left_factor,right_factor=[v[good] for v in (source,index,theta,c,weight,left_factor,right_factor)]
                weight=weight*c**(-1/self.eis-1)
                matrix=sp.coo_matrix((np.r_[weight*(1-theta)*left_factor,weight*theta*right_factor],
                    (np.r_[source,source],np.r_[index,index+1])),shape=(self.na,self.na)).tocsr()
                matrix.eliminate_zeros();matrices.append(matrix)
        return matrices

    def solve_policy(self,warm=None,tolerance=1e-11,maxit=60,verbose=True):
        started=time.perf_counter();current=self.c_pts.copy() if warm is None else np.asarray(warm,float).copy()
        mapped=self.egm_map(current);history=[];matrices=None;steps=[]
        warm_steps=0
        if not self.labor and float(np.max(abs(mapped-current)))>.1:
            for j in range(100):
                current=mapped;mapped=self.egm_map(current);warm_steps+=1
                maximum=float(np.max(abs(mapped-current)))
                if verbose and j%20==19:print(f'[scenario {self.key} original-map warm] {j+1} residual={maximum:.12g}',flush=True)
                if maximum<.01:break
        capped_origin=bool(np.any((self.base==0)&(self.q>0)) and self.transfer==0 and self.a[0]==0)
        if capped_origin:
            current[:,:,0]=mapped[:,:,0];mapped=self.egm_map(current)
        hh=self.household(1);beta=np.asarray(self.beta)
        if beta.ndim==1:beta=beta[:,None]
        if hasattr(self,'joint_P'):Pstate=np.asarray(self.joint_P)
        else:Pstate=np.kron(np.asarray(getattr(self,'beta_transition',np.eye(self.nb))),np.asarray(self.P))
        for iteration in range(maxit+1):
            residual=mapped-current;maximum=float(np.max(abs(residual)));history.append(maximum)
            if verbose:print(f'[scenario {self.key} na{self.na}] {iteration} residual={maximum:.12g} seconds={time.perf_counter()-started:.2f}',flush=True)
            if maximum<=tolerance:
                check=float(np.max(abs(self.egm_map(current)-current)))
                if check>tolerance:raise RuntimeError('Generic EGM residual failed')
                self.set_policy(current);report=dict(residual=check,tolerance=tolerance,iterations=iteration,residual_history=history,seconds=time.perf_counter()-started,method='safeguarded moving-knot Newton-Krylov; original generic EGM map',original_map_warm_steps=warm_steps,steps=steps)
                self.diagnostics['policy']=report;return report
            if iteration==maxit:break
            if matrices is None or iteration%3==0 or maximum>1e-4:self.set_policy(current);matrices=self._matrices()
            factor=beta[:,:,None]*(1-self.delta)*(1+self.r)*mapped**(1+1/self.eis)
            shape=current.shape
            def derivative(direction):
                v=np.asarray(direction).reshape(shape)
                integrated=np.asarray([M@row for M,row in zip(matrices,v.reshape(-1,self.na))]).reshape(shape)
                out=v-factor*hh.expected(integrated)
                return out.ravel()
            op=LinearOperator((current.size,current.size),matvec=derivative,dtype=float)
            blocks=[]
            for s,M in enumerate(matrices):
                scale=factor.reshape(-1,self.na)[s]*Pstate[s,s]
                blocks.append(splu((sp.eye(self.na)-sp.diags(scale)@M).tocsc()))
            def precondition(v):return np.asarray([block.solve(row) for block,row in zip(blocks,np.asarray(v).reshape(-1,self.na))]).ravel()
            pre=LinearOperator(op.shape,matvec=precondition,dtype=float)
            step,info=gmres(op,residual.ravel(),M=pre,rtol=1e-9,atol=tolerance*.001,restart=80,maxiter=20)
            linear_error=float(np.max(abs(derivative(step)-residual.ravel())))
            if info and (not np.isfinite(linear_error) or linear_error>max(tolerance*.01,maximum*1e-5)):
                step=residual.ravel();matrices=None
            step=step.reshape(shape);accepted=False
            for power in range(17):
                weight=2.**(-power);trial=current+weight*step
                if capped_origin:trial[:,:,0]=(1-weight)*current[:,:,0]+weight*mapped[:,:,0]
                try:newmap=self.egm_map(trial)
                except (ValueError,RuntimeError,FloatingPointError):continue
                error=float(np.max(abs(newmap-trial)))
                if np.isfinite(error) and error<maximum:
                    current,mapped=trial,newmap;steps.append(dict(weight=weight,linear_residual=linear_error));accepted=True
                    if error>.7*maximum:matrices=None
                    break
            if not accepted:
                trial=.5*(current+mapped);newmap=self.egm_map(trial);error=float(np.max(abs(newmap-trial)))
                if error<maximum:current,mapped=trial,newmap;matrices=None
                else:raise RuntimeError(f'Generic EGM line search failed at {maximum}')
        raise RuntimeError(f'Generic EGM did not converge: {history[-1]}')

    def solve_distribution(self,tolerance=2e-11):
        started=time.perf_counter();hh=self.household(1)
        rr=np.full((self.nb,self.nz),self.r)
        reports,lots,gap=hh._operators(PiecewisePolicy(self.c_pts,self.x_pts),rr,np.full_like(rr,self.transfer),np.ones_like(rr),-1)
        ns=self.nb*self.nz
        if hasattr(self,'joint_P'):P=np.asarray(self.joint_P)
        else:P=np.kron(np.asarray(getattr(self,'beta_transition',np.eye(self.nb))),np.asarray(self.P))
        count,labels=connected_components(sp.csr_matrix(P),directed=True,connection='strong')
        D=np.zeros((ns,self.na));birth=self.birth.reshape(ns,self.na);lotteries=[lots[b,z] for b in range(self.nb) for z in range(self.nz)]
        records=[]
        for group in range(count):
            states=np.flatnonzero(labels==group);outside=np.flatnonzero(labels!=group)
            if outside.size and np.max(abs(P[np.ix_(states,outside)]))>1e-13:continue
            mass=float(self.state_mass.ravel()[states].sum())
            if mass==0:continue
            transition=P[np.ix_(states,states)];size=len(states)*self.na
            ref=birth[states].copy()/mass
            if ref.sum()==0:ref[:,0]=self.state_mass.ravel()[states]/mass
            ref/=ref.sum();s=1-self.delta
            def forward(v):
                v=np.asarray(v).reshape(len(states),self.na)
                end=np.asarray([lotteries[state]@row for state,row in zip(states,v)])/self.support_mass
                return transition.T@end
            def matvec(v):
                val=np.asarray(v).reshape(ref.shape);out=val-s*forward(val)
                if not self.delta:out=out+ref*val.sum()
                return out.ravel()
            rhs=self.delta*ref if self.delta else ref
            preblocks=[splu((sp.eye(self.na)-s*transition[i,i]*lotteries[state]/self.support_mass).tocsc()) for i,state in enumerate(states)]
            def precondition(v):return np.asarray([lu.solve(row) for lu,row in zip(preblocks,np.asarray(v).reshape(ref.shape))]).ravel()
            op=LinearOperator((size,size),matvec=matvec,dtype=float);pre=LinearOperator((size,size),matvec=precondition,dtype=float)
            answer,info=gmres(op,rhs.ravel(),M=pre,x0=ref.ravel(),rtol=1e-12,atol=1e-14,restart=100,maxiter=150)
            value=answer.reshape(ref.shape)
            minimum=float(value.min())
            if not np.isfinite(value).all() or minimum<-1e-8:raise RuntimeError(f'Invalid stationary distribution {minimum}, info={info}')
            value=np.maximum(value,0);value/=value.sum()
            fresh=s*forward(value)+self.delta*ref
            residual=float(np.max(abs(fresh-value)))
            if residual*mass>tolerance:raise RuntimeError(f'Stationary residual {residual*mass} exceeds tolerance, GMRES {info}')
            D[states]=mass*value;records.append(dict(states=len(states),mass=mass,residual=residual*mass,gmres_info=int(info),minimum_unclipped=minimum))
        if abs(D.sum()-1)>1e-10:raise RuntimeError('Stationary recurrent classes lost population mass')
        self.D=D.reshape(self.nb,self.nz,self.na)
        self.Dend=np.asarray([L@d for L,d in zip(lotteries,D)]).reshape(self.D.shape)
        self.lotteries=lots
        self.diagnostics['distribution']=dict(residual=max(r['residual'] for r in records),lottery_column_mass_gap=gap,total_mass=float(self.D.sum()),classes=records,seconds=time.perf_counter()-started)
        self.stationary_report={key:float(np.sum(self.D*value)) for key,value in reports.items()}
        if self.labor:self.Y_ss=self.stationary_report['effective_labor']/self.support_mass
        return self.diagnostics['distribution']

    def impact(self,delta=0.):
        hh=self.household(1);total=0.
        for b in range(self.nb):
            for z in range(self.nz):
                context=hh._context(b,z,None,self.r,self.transfer+delta,1.)
                out=self.income_adapter.expectation((1+self.r)*self.a+self.transfer+delta,hh._state(self.base,b,z),hh._state(self.q,b,z),self.x_pts[b,z],self.c_pts[b,z],self.mu,self.sd,nodes=self.nodes,eis=self.eis,context=context,compute_mu=False)
                total+=float(self.D[b,z]@out['c'])
        return total

    def save(self,case):
        case=Path(case);case.mkdir(parents=True,exist_ok=True)
        names=('a','beta','beta_weights','P','pz','base','q','state_mass','birth','c_pts','x_pts','D','Dend','joint_P','beta_transition')
        np.savez_compressed(case/'model.npz',**{key:getattr(self,key) for key in names if hasattr(self,key)})
        scalar_names=('key','label','r','transfer','annual_gdp','sd','mu','nodes','eis','delta','labor','chi','frisch','aftertax_income','asset_offset','Y_ss','input_fingerprint','calibration','marginal_utility_cap')
        meta={key:getattr(self,key) for key in scalar_names if hasattr(self,key)}
        meta.update(model_class='ScenarioModel',interpolation='linear',diagnostics=self.diagnostics,
            input_metadata={key:value for key,value in self.inputs.items() if not isinstance(value,np.ndarray) and key!='warm_c_pts'},
            stationary_report=getattr(self,'stationary_report',{}))
        (case/'model_metadata.json').write_text(json.dumps(_jsonable(meta),indent=2,allow_nan=False))

    @classmethod
    def load(cls,case):
        case=Path(case);meta=json.loads((case/'model_metadata.json').read_text())
        with np.load(case/'model.npz') as saved:
            inputs={k:saved[k].copy() for k in saved.files if k not in ('c_pts','x_pts','D','Dend')}
            inputs.update(meta.get('input_metadata',{}));inputs.update({k:meta[k] for k in ('key','label','r','transfer','annual_gdp','eis','delta','labor','chi','frisch','aftertax_income','asset_offset','calibration') if k in meta})
            inputs['fingerprint']=meta.get('input_fingerprint','')
            model=cls(inputs,meta['sd'],meta['nodes']);model.set_policy(saved['c_pts'])
            model.D=saved['D'].copy();model.Dend=saved['Dend'].copy()
        model.diagnostics=meta['diagnostics'];model.stationary_report=meta.get('stationary_report',{})
        if 'Y_ss' in meta:model.Y_ss=meta['Y_ss']
        return model


def warm_from_main(model,case=None):
    from household_model import NoiseModel
    path=Path(case or WORK/'results/na800/sd0.005')
    if not (path/'model.npz').exists():return None
    old=NoiseModel.load(path);warm=np.empty_like(model.c_pts)
    beta=np.asarray(model.beta)
    for b in range(model.nb):
        for z in range(model.nz):
            value=beta[b] if beta.ndim==1 else beta[b,z]
            near=int(np.argmin(abs(old.beta-value)));old_z=min(z,old.nz-1)
            cp=old.c_pts[near,old_z]
            warm[b,z]=np.interp(model.a,old.a,cp)
            tail=model.a>old.a[-1]
            warm[b,z,tail]=cp[-1]+(cp[-1]-cp[-2])/(old.a[-1]-old.a[-2])*(model.a[tail]-old.a[-1])
    if model.zero_first_node:warm[:,:,0]=0.
    return warm


def main():
    p=argparse.ArgumentParser(description="")
    p.add_argument('--keys',nargs='+',choices=SCENARIO_KEYS,default=['baseline'])
    p.add_argument('--n-a',type=int,default=800);p.add_argument('--sigma',type=float,default=.005)
    p.add_argument('--nodes',type=int,default=16)
    p.add_argument('--root',type=Path,default=WORK/'results/paper_review/scenarios')
    a=p.parse_args()
    for key in a.keys:
        inputs=load_scenario_inputs(WORK,key,a.n_a)
        existing=a.root/key/'model_metadata.json'
        warm=None
        if existing.exists():
            old=json.loads(existing.read_text())
            if old.get('sd')==a.sigma and old.get('nodes')==a.nodes and old.get('input_fingerprint')==inputs['fingerprint']:
                with np.load(a.root/key/'model.npz') as saved:count=len(saved['a'])
                if count==a.n_a:
                    print('[scenario resume]',key,str(a.root/key),flush=True);continue
            previous=ScenarioModel.load(a.root/key)
            if previous.c_pts.shape==(len(inputs['beta_weights']),np.asarray(inputs['base']).shape[-2],a.n_a):
                warm=previous.c_pts.copy()
                if not np.array_equal(previous.a,inputs['a']):
                    for b in range(previous.nb):
                        for z in range(previous.nz):
                            warm[b,z]=np.interp(inputs['a'],previous.a,previous.c_pts[b,z])
                            tail=inputs['a']>previous.a[-1]
                            warm[b,z,tail]=previous.c_pts[b,z,-1]+(previous.c_pts[b,z,-1]-previous.c_pts[b,z,-2])/(previous.a[-1]-previous.a[-2])*(inputs['a'][tail]-previous.a[-1])
        calibrated=WORK/CALIBRATION_DIR/key/f'sd{a.sigma:g}'
        if warm is None and key!='baseline' and (calibrated/'model.npz').exists():
            previous=ScenarioModel.load(calibrated)
            if np.array_equal(previous.a,inputs['a']):warm=previous.c_pts.copy()
        model=ScenarioModel(inputs,a.sigma,a.nodes)
        model.solve_policy(warm=warm if warm is not None else warm_from_main(model));model.solve_distribution();model.save(a.root/key)
        print(json.dumps(dict(key=key,case=str(a.root/key),C_ss=model.impact(),A_ss=float(np.sum(model.Dend*model.a))/model.support_mass,diagnostics=model.diagnostics),allow_nan=False),flush=True)


if __name__=='__main__':main()
