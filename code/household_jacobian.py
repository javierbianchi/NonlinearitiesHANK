# Household Jacobians, analytical (sequence-space), for income, interest rate and targeted transfers; also save, load and validate them.
from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path

import numpy as np
import scipy.sparse as sp

import integration as I
from transition_paths import HouseholdPath, IncomeIntegration


def _hash_arrays(m):
    return {k:hashlib.sha256(np.ascontiguousarray(getattr(m,k)).tobytes()).hexdigest()
            for k in ('a','base','q','P','beta','c_pts','x_pts','D','Dend')}


def _coo(rows,cols,values,n):
    answer=sp.coo_matrix((values,(rows,cols)),shape=(n,n)).tocsr()
    answer.eliminate_zeros()
    return answer


def _build(hh,nodes):
    m=hh.m;n=m.na;shape=hh.shape
    if m.sd<=0:raise ValueError('Analytic Jacobians require positive continuous noise')
    if not isinstance(hh.adapter,IncomeIntegration):
        raise NotImplementedError('This affine-income Jacobian needs the explicit labor extension for a labor adapter')
    R=1+m.r;A=R*m.a+m.transfer;eis=hh.eis;p=1/eis
    matrices={};transport={};rowsC=np.zeros(shape);rowsLambda=np.zeros(shape);zero_diagnostics=[]
    euler={name:np.zeros(shape) for name in ('transfer','labor_scale')}
    direct={name:{out:np.zeros(shape) for out in ('C','A','lambda','Dend')}
            for name in ('transfer','labor_scale','r')}
    for b in range(m.nb):
        for z in range(m.nz):
            xp,cp=m.x_pts[b,z],m.c_pts[b,z]
            allbase=hh._state(m.base,b,z);allq=hh._state(m.q,b,z)
            positive=(allbase>0)&(allq>0)
            zero=float(allq[(allbase==0)&(allq>0)].sum())
            base,q=allbase[positive],allq[positive]
            if not len(base):base,q=np.array([1.]),np.array([0.])
            pieces=I.policy_intervals(A,base,xp,cp,m.mu,m.sd)
            src=pieces['source'];atom=pieces['atom'];sl=pieces['slope']
            mass,_,my=I._moments(pieces,m.mu,m.sd)
            xx=A[src]+my
            mid=A[src]+pieces['base']*np.exp(.5*(pieces['log_left']+pieces['log_right']))
            j=np.clip(np.searchsorted(xp,mid,side='right')-1,0,n-2)
            frac=(xx-xp[j])/(xp[j+1]-xp[j])
            active=mid>=xp[0]
            wt=m.D[b,z,src]*q[atom]*mass*(1-sl)*active
            policy_rows=np.r_[j,j+1]
            policy_values=np.r_[wt*(1-frac),wt*frac]
            rowsC[b,z]=np.bincount(policy_rows,weights=policy_values,minlength=n)
            ap_mid=mid-(pieces['c_ref']+sl*(mid-pieces['x_ref']))
            k=np.clip(np.searchsorted(m.a,ap_mid,side='right')-1,0,n-2)
            width=m.a[k+1]-m.a[k]
            interior=(ap_mid>m.a[0])&(ap_mid<m.a[-1])
            tweight=wt*interior/width
            lo=tweight*(1-frac);hi=tweight*frac
            transport[b,z]=_coo(np.r_[k,k+1,k,k+1],np.r_[j,j,j+1,j+1],
                np.r_[lo,-lo,hi,-hi],n)
            for name,h in (('transfer',np.ones(len(src))),('labor_scale',my),('r',m.a[src])):
                current=m.D[b,z,src]*q[atom]*mass*h
                direct[name]['C'][b,z,0]=np.sum(current*sl)
                dw=current*(1-sl)*interior/width
                direct[name]['Dend'][b,z]=np.bincount(np.r_[k,k+1],
                    weights=np.r_[-dw,dw],minlength=n)
                direct[name]['A'][b,z,0]=np.dot(m.a,direct[name]['Dend'][b,z])/m.support_mass
            gap=xp[0]-A[:,None]
            logy=np.log(np.maximum(gap,np.finfo(float).tiny)/base[None,:])
            tt=(logy-m.mu)/m.sd
            density=np.exp(-.5*tt**2)/(np.sqrt(2*np.pi)*m.sd*np.maximum(gap,np.finfo(float).tiny))
            density=np.where((gap>0)&(np.abs(tt)<I.TRUNC),density,0.)
            gd=(density@q)*m.D[b,z]
            rowsLambda[b,z,0]=gd.sum()
            direct['transfer']['lambda'][b,z,0]=-gd.sum()
            direct['r']['lambda'][b,z,0]=-np.dot(gd,m.a)
            direct['labor_scale']['lambda'][b,z,0]=-np.sum(m.D[b,z,:,None]*density*gap*q[None,:])
            quad=I.quadrature_on_intervals(pieces,m.mu,m.sd,nodes=nodes)
            ip=quad['interval'];ss=src[ip];aa=atom[ip]
            y=pieces['base'][ip,None]*np.exp(quad['xi'])
            x=A[ss,None]+y;slope=sl[ip,None]
            c=pieces['c_ref'][ip,None]+slope*(x-pieces['x_ref'][ip,None])
            ew=quad['weight']*q[aa,None]*c**(-p-1)
            for name,h in (('transfer',1.),('labor_scale',y)):
                euler[name][b,z]=np.bincount(np.repeat(ss,quad['xi'].shape[1]),
                    weights=(ew*slope*h).ravel(),minlength=n)
            rr=np.broadcast_to(ss[:,None],x.shape).ravel();flatx=x.ravel()
            ww=(ew*(1-slope)).ravel();keep=flatx>=xp[0]
            rr,flatx,ww=rr[keep],flatx[keep],ww[keep]
            jj=np.clip(np.searchsorted(xp,flatx,side='right')-1,0,n-2)
            f=(flatx-xp[jj])/(xp[jj+1]-xp[jj])
            matrices[b,z]=_coo(np.r_[rr,rr],np.r_[jj,jj+1],np.r_[ww*(1-f),ww*f],n)
            if zero:
                c=I._eval_policy(A,xp,cp);slope,_,_=I._policy_coefficients(A,xp,cp)
                if np.any(c<0):raise ValueError('Infeasible true-zero-income derivative branch')
                j=np.clip(np.searchsorted(xp,A,side='right')-1,0,n-2)
                exact_kink=(A==xp[j])|(A==xp[j+1])
                if np.any(exact_kink & (m.D[b,z]>0)):
                    raise ValueError(f'True-zero-income atom lies exactly on a PL knot at beta={b}, state={z}')
                frac=(A-xp[j])/(xp[j+1]-xp[j]);active=A>=xp[0]
                mass0=zero*m.support_mass;weighted=m.D[b,z]*mass0
                dc0=(1-slope)*(1-frac)*active;dc1=(1-slope)*frac*active
                rowsC[b,z]+=np.bincount(np.r_[j,j+1],weights=np.r_[weighted*dc0,weighted*dc1],minlength=n)
                ap=A-c;k=np.clip(np.searchsorted(m.a,ap,side='right')-1,0,n-2)
                inside=(ap>m.a[0])&(ap<m.a[-1]);width=m.a[k+1]-m.a[k]
                d0=weighted*dc0*inside/width;d1=weighted*dc1*inside/width
                transport[b,z]+=_coo(np.r_[k,k+1,k,k+1],np.r_[j,j,j+1,j+1],np.r_[d0,-d0,d1,-d1],n)
                for name,h in (('transfer',np.ones(n)),('r',m.a)):
                    direct[name]['C'][b,z,0]+=float(weighted@(slope*h))
                    dw=weighted*(1-slope)*h*inside/width
                    dend=np.bincount(np.r_[k,k+1],weights=np.r_[-dw,dw],minlength=n)
                    direct[name]['Dend'][b,z]+=dend
                    direct[name]['A'][b,z,0]+=float(m.a@dend)/m.support_mass
                cap=getattr(m,'marginal_utility_cap',1.e16)
                cap=1.e16 if cap is None else float(cap)
                valid=(c>0)&(c>cap**(-1/p));mup=np.zeros(n)
                mup[valid]=c[valid]**(-p-1)
                euler['transfer'][b,z]+=mass0*mup*slope
                matrices[b,z]+=_coo(np.r_[np.arange(n),np.arange(n)],np.r_[j,j+1],
                    np.r_[mass0*mup*dc0,mass0*mup*dc1],n)
                distances=np.minimum(abs(A-xp[j]),abs(A-xp[j+1]))
                zero_diagnostics.append(dict(beta_index=b,state_index=z,probability=zero,
                    marginal_utility_cap=cap,capped_source_nodes=int(np.sum(~valid)),
                    minimum_cash_distance_to_policy_knot=float(distances.min()),
                    deterministic_indicator_derivative=0.))
    beta=np.asarray(m.beta)
    if beta.ndim==1:beta=beta[:,None]
    scale=beta[:,:,None]*hh.survival*R*m.c_pts**(1+p)
    forcing={name:scale*hh.expected(value) for name,value in euler.items()}
    forcing['r']=-eis*m.c_pts/R+m.a*forcing['transfer']
    forcing['eps_beta']=-eis*m.c_pts
    return dict(matrices=matrices,transport=transport,rows={'C':rowsC,'lambda':rowsLambda},
                direct=direct,forcing=forcing,scale=scale,kind='affine income',zero_income_states=zero_diagnostics)


def _build_labor(hh,nodes):
    from labor import _parameters
    m=hh.m;n=m.na;R=1+m.r;A=R*m.a+m.transfer;eis=hh.eis;um=1/eis
    shape=hh.shape;matrices={};transport={}
    rows={out:np.zeros(shape) for out in ('C','n','effective_labor','lambda')}
    names=('transfer','labor_scale','dividend_income','r')
    direct={name:{out:np.zeros(shape) for out in ('C','n','effective_labor','lambda','Dend')}
            for name in names}
    euler={name:np.zeros(shape) for name in ('transfer','labor_scale','dividend_income')}
    for b in range(m.nb):
        for z in range(m.nz):
            xp,cp=m.x_pts[b,z],m.c_pts[b,z]
            base=hh._state(m.base,b,z);q=hh._state(m.q,b,z)
            context=hh._context(b,z,-1,m.r,m.transfer,1.)
            chi,nu,p,wage_unit,kappa=_parameters(context,eis)
            if kappa:raise ValueError('Labor Jacobian steady correlated dividends must be zero')
            points=hh.adapter._points(A,base,q,xp,cp,m.mu,m.sd,nodes,eis,context)
            v=points['values'];src=points['source'].ravel();w=points['wage'].ravel()
            wt=points['weight'].ravel();D=m.D[b,z,src];j=v['index'].ravel();f=v['theta'].ravel()
            cc,nn,ap=(v[k].ravel() for k in ('c','n','a'))
            ca,na,aa=(v[k].ravel() for k in ('dc_dA','dn_dA','da_dA'))
            active=~v['constrained'].ravel();eta=w/wage_unit
            wpower=w**(1+nu)/chi**nu
            mc0=1+p*wpower*cp[j]**(-p-1);mc1=1+p*wpower*cp[j+1]**(-p-1)
            nj0=(w/chi)**nu*cp[j]**(-p);nj1=(w/chi)**nu*cp[j+1]**(-p)
            dc0=(1-f)*(1-ca*mc0)*active;dc1=f*(1-ca*mc1)*active
            dn0=(1-f)*(-p*nj0/cp[j]-na*mc0)*active
            dn1=f*(-p*nj1/cp[j+1]-na*mc1)*active
            da0=-aa*(1-f)*mc0*active;da1=-aa*f*mc1*active
            for out,a0,a1 in (('C',dc0,dc1),('n',dn0,dn1),('effective_labor',eta*dn0,eta*dn1)):
                rows[out][b,z]=np.bincount(np.r_[j,j+1],weights=np.r_[D*wt*a0,D*wt*a1],minlength=n)
            k=np.clip(np.searchsorted(m.a,ap,side='right')-1,0,n-2)
            width=m.a[k+1]-m.a[k];inside=(ap>m.a[0])&(ap<m.a[-1])
            t0=D*wt*da0*inside/width;t1=D*wt*da1*inside/width
            transport[b,z]=_coo(np.r_[k,k+1,k,k+1],np.r_[j,j,j+1,j+1],
                np.r_[-t0,t0,-t1,t1],n)
            dcw=ca*(1+nu)*w*nn;dnw=nu*nn+na*(1+nu)*w*nn
            daw=aa*(1+nu)*w*nn
            for name,dc,dn,da in (('transfer',ca,na,aa),
                    ('r',ca*m.a[src],na*m.a[src],aa*m.a[src]),
                    ('labor_scale',dcw,dnw,daw),
                    ('dividend_income',ca*eta,na*eta,aa*eta)):
                direct[name]['C'][b,z,0]=float(np.sum(D*wt*dc))
                direct[name]['n'][b,z,0]=float(np.sum(D*wt*dn))
                direct[name]['effective_labor'][b,z,0]=float(np.sum(D*wt*eta*dn))
                dw=D*wt*da*inside/width
                direct[name]['Dend'][b,z]=np.bincount(np.r_[k,k+1],weights=np.r_[-dw,dw],minlength=n)
                if name in euler:euler[name][b,z]=np.bincount(src,weights=wt*cc**(-um-1)*dc,minlength=n)
            matrices[b,z]=_coo(np.r_[src,src],np.r_[j,j+1],
                np.r_[wt*cc**(-um-1)*dc0,wt*cc**(-um-1)*dc1],n)
            gap=cp[0]-A[:,None]
            logw=(np.log(np.maximum(gap,np.finfo(float).tiny))+p*np.log(cp[0])+nu*np.log(chi))/(1+nu)
            logxi=logw-np.log(base[None,:]);tt=(logxi-m.mu)/m.sd
            fd=np.exp(-.5*tt**2)/(np.sqrt(2*np.pi)*m.sd)
            fd=np.where((gap>0)&(np.abs(tt)<I.TRUNC),fd,0.)
            weight=m.D[b,z,:,None]*q[None,:]*fd
            safe=np.maximum(gap,np.finfo(float).tiny)
            dA=-weight/((1+nu)*safe)
            rows['lambda'][b,z,0]=float(np.sum(weight*(1/safe+p/cp[0])/(1+nu)))
            direct['transfer']['lambda'][b,z,0]=float(dA.sum())
            direct['r']['lambda'][b,z,0]=float(np.sum(dA*m.a[:,None]))
            direct['labor_scale']['lambda'][b,z,0]=-float(weight.sum())
            direct['dividend_income']['lambda'][b,z,0]=float(np.sum(dA*np.exp(logw)/wage_unit))
    beta=np.asarray(m.beta)
    if beta.ndim==1:beta=beta[:,None]
    scale=beta[:,:,None]*hh.survival*R*m.c_pts**(1+um)
    forcing={name:scale*hh.expected(val) for name,val in euler.items()}
    forcing['r']=-eis*m.c_pts/R+m.a*forcing['transfer']
    forcing['eps_beta']=-eis*m.c_pts
    return dict(matrices=matrices,transport=transport,rows=rows,direct=direct,
        forcing=forcing,scale=scale,kind='endogenous labor; linear nonlabor-cash c and hours')


def household_jacobians(model_or_household,T=200,inputs=('r','transfer','labor_scale','eps_beta'),*,nodes=None,verbose=False):
    started=time.perf_counter()
    hh=model_or_household if isinstance(model_or_household,HouseholdPath) else HouseholdPath(model_or_household,T)
    m=hh.m;T=int(hh.T if isinstance(model_or_household,HouseholdPath) else T)
    inputs=tuple(inputs);nodes=hh.nodes if nodes is None else int(nodes)
    from labor import LaborAdapter
    before=_hash_arrays(m)
    labor=isinstance(hh.adapter,LaborAdapter)
    op=_build_labor(hh,nodes) if labor else _build(hh,nodes)
    if labor and tuple(inputs)==('r','transfer','labor_scale','eps_beta'):
        inputs=tuple(inputs)+('dividend_income',)
    reports,lots,mass_gap=hh.steady_operators()
    forecasts={'C':reports['c'].copy(),'lambda':reports['lambda'].copy(),
        'A':np.array([[lots[b,z].T@m.a/m.support_mass for z in range(m.nz)] for b in range(m.nb)])}
    if labor:
        forecasts.update({out:reports[out].copy() for out in ('n','effective_labor')})
    def policy_step(v):
        integrated=np.array([[op['matrices'][b,z]@v[b,z] for z in range(m.nz)] for b in range(m.nb)])
        return op['scale']*hh.expected(integrated)
    def forward(d):
        end=np.array([[lots[b,z]@d[b,z] for z in range(m.nz)] for b in range(m.nb)])/m.support_mass
        if hh.delta:end=hh.survival*end+hh.delta*hh.birth*d.sum()
        return hh.exog_forward(end)
    answer={out:{} for out in forecasts};mass_errors={}
    for name in inputs:
        if name not in op['forcing']:raise ValueError(f'Unknown household input {name}')
        news={out:np.zeros(T) for out in forecasts};dist=np.empty((np.prod(hh.shape),T))
        v=op['forcing'][name].copy() if name=='eps_beta' else np.zeros(hh.shape)
        for s in range(T):
            if s:
                v=op['forcing'][name].copy() if s==1 and name!='eps_beta' else policy_step(v)
            dend=np.array([[op['transport'][b,z]@v[b,z] for z in range(m.nz)] for b in range(m.nb)])
            for out,row in op['rows'].items():news[out][s]=float(np.sum(row*v))
            if s==0 and name!='eps_beta':
                dend+=op['direct'][name]['Dend']
                for out in op['rows']:news[out][s]+=float(op['direct'][name][out].sum())
            news['A'][s]=float(np.sum(dend*m.a))/m.support_mass
            dist[:,s]=hh.exog_forward(hh.survival*dend/m.support_mass).ravel()
        mass_errors[name]=float(np.max(np.abs(dist.sum(axis=0))))
        for out,initial in forecasts.items():
            F=np.empty((T,T));F[0]=news[out]
            forecast=initial.copy()
            for t in range(1,T):
                F[t]=forecast.ravel()@dist
                expected=hh.expected(forecast)
                forecast=np.array([[lots[b,z].T@expected[b,z]/m.support_mass
                    for z in range(m.nz)] for b in range(m.nb)])*hh.survival
                if hh.delta:forecast+=hh.delta*float(np.sum(hh.birth*expected))
            J=F.copy()
            for t in range(1,T):J[t,1:]+=J[t-1,:-1]
            answer[out][name]=J
        if verbose:print(f'[analytic HH Jacobian] {name}: {time.perf_counter()-started:.2f}s',flush=True)
    unchanged=before==_hash_arrays(m)
    if not unchanged:raise RuntimeError('Analytic Jacobian changed source model arrays')
    answer['metadata']=dict(T=T,n_a=int(m.na),sigma=float(m.sd),nodes=nodes,
        inputs=list(inputs),method='analytic moving-knot fake news',representation=op['kind'],
        euler_rule='all policy knots; GL intervals subdivided at 2 standard deviations',
        original_income_atoms=int(m.nk),eis=hh.eis,mortality=hh.delta,
        zero_income_states=op.get('zero_income_states',[]),
        maximum_steady_lottery_mass_gap=float(mass_gap),news_distribution_mass_errors=mass_errors,
        source_model_arrays_unchanged=unchanged,source_array_hashes=before,seconds=time.perf_counter()-started)
    return answer


def save_jacobians(result,path):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    arrays={f'{out}__{name}':value for out,inputs in result.items() if out!='metadata'
            for name,value in inputs.items()}
    temporary=path.with_name(path.stem+'.temporary.npz')
    np.savez_compressed(temporary,**arrays)
    temporary.replace(path)
    meta=path.with_suffix('.json');temporary_meta=meta.with_name(meta.name+'.temporary')
    temporary_meta.write_text(json.dumps(result.get('metadata',{}),indent=2)+'\n',encoding='utf-8')
    temporary_meta.replace(meta)


def load_jacobians(path):
    path=Path(path);result={out:{} for out in ('C','A','lambda')}
    with np.load(path) as arrays:
        for key in arrays.files:
            out,name=key.split('__',1);result.setdefault(out,{})[name]=arrays[key]
    result['metadata']=json.loads(path.with_suffix('.json').read_text(encoding='utf-8'))
    return result


_REVIEW=Path(__file__).resolve().parents[1]/'results/paper_review'
PAPER_JACOBIAN=_REVIEW/'household_jacobian_baseline_800_T200_fd_central_1e-6.npz'
ANALYTIC_JACOBIAN=_REVIEW/'household_jacobian_baseline_800_T200.npz'


def paper_household_jacobians(model):
    data=load_jacobians(PAPER_JACOBIAN);meta=data['metadata']
    recorded=meta.get('source_array_hashes',{});current=_hash_arrays(model)
    if not recorded or any(current.get(k)!=v for k,v in recorded.items()):
        raise ValueError(f'{PAPER_JACOBIAN} was not built from this model')
    if meta.get('T')!=200 or meta.get('nodes')!=model.nodes:
        raise ValueError(f'{PAPER_JACOBIAN} horizon or quadrature differs from this model')
    return data


def income_cutoff(model_or_household,recipient_share):
    from scipy.optimize import brentq
    hh=model_or_household if isinstance(model_or_household,HouseholdPath) else HouseholdPath(model_or_household,1)
    m=hh.m;p=float(recipient_share)
    if not 0<p<=1:raise ValueError('recipient_share must be in (0,1]')
    if p==1:return float('inf')
    if m.sd<=0:raise ValueError('Continuous income quantile requires positive noise')
    low,high=np.inf,-np.inf
    for b in range(m.nb):
        for z in range(m.nz):
            v=np.log(hh._state(m.base,b,z))
            low=min(low,float(v.min()+m.mu-I.TRUNC*m.sd))
            high=max(high,float(v.max()+m.mu+I.TRUNC*m.sd))
    def cdf(logcut):
        total=0.
        for b in range(m.nb):
            for z in range(m.nz):
                base=hh._state(m.base,b,z);q=hh._state(m.q,b,z)
                v=np.clip((logcut-np.log(base)-m.mu)/m.sd,-I.TRUNC,I.TRUNC)
                total+=m.D[b,z].sum()*float(I._normal_mass(-I.TRUNC,v)@q)
        return total/m.support_mass
    return float(np.exp(brentq(lambda v:cdf(v)-p,low,high,xtol=1e-13)))


def targeted_transfer_impulse(model_or_household,recipient_share,T=200,*,cutoff=None):
    hh=model_or_household if isinstance(model_or_household,HouseholdPath) else HouseholdPath(model_or_household,T)
    m=hh.m;T=hh.T;p=float(recipient_share)
    cut=income_cutoff(hh,p) if cutoff is None else float(cutoff)
    if not isinstance(hh.adapter,IncomeIntegration):raise NotImplementedError('Targeted labor response requires its explicit adapter')
    A=(1+m.r)*m.a+m.transfer;dend=np.zeros(hh.shape);c0=lambda0=mass0=0.
    for b in range(m.nb):
        for z in range(m.nz):
            xp,cp=m.x_pts[b,z],m.c_pts[b,z];base=hh._state(m.base,b,z);q=hh._state(m.q,b,z)
            v=I.policy_intervals(A,base,xp,cp,m.mu,m.sd)
            v['log_right']=np.minimum(v['log_right'],np.log(cut/v['base']))
            keep=v['log_right']>v['log_left'];v={k:(x[keep] if isinstance(x,np.ndarray) else x) for k,x in v.items()}
            prob,_,my=I._moments(v,m.mu,m.sd);src=v['source'];sl=v['slope']
            weight=m.D[b,z,src]*q[v['atom']]*prob
            mass0+=weight.sum();c0+=float(weight@sl)/p
            mid=v['A']+v['base']*np.exp(.5*(v['log_left']+v['log_right']))
            ap=mid-(v['c_ref']+sl*(mid-v['x_ref']))
            k=np.clip(np.searchsorted(m.a,ap,side='right')-1,0,m.na-2)
            inside=(ap>m.a[0])&(ap<m.a[-1])
            dw=weight*(1-sl)*inside/((m.a[k+1]-m.a[k])*p)
            dend[b,z]=np.bincount(np.r_[k,k+1],weights=np.r_[-dw,dw],minlength=m.na)
            gap=xp[0]-A[:,None];logy=np.log(np.maximum(gap,np.finfo(float).tiny)/base[None,:])
            tt=(logy-m.mu)/m.sd
            density=np.exp(-.5*tt**2)/(np.sqrt(2*np.pi)*m.sd*np.maximum(gap,np.finfo(float).tiny))
            density=np.where((gap>0)&(gap<=cut)&(np.abs(tt)<I.TRUNC),density,0.)
            lambda0-=float(np.sum(m.D[b,z,:,None]*density*q[None,:]))/p
    out={k:np.empty(T) for k in ('C','A','lambda')}
    out['C'][0]=c0;out['A'][0]=float(np.sum(dend*m.a))/m.support_mass;out['lambda'][0]=lambda0
    if T>1:
        reports,lots,massgap=hh.steady_operators()
        avec=np.array([[lots[b,z].T@m.a/m.support_mass for z in range(m.nz)] for b in range(m.nb)])
    D=hh.exog_forward(hh.survival*dend/m.support_mass)
    for t in range(1,T):
        for k,v in (('C',reports['c']),('A',avec),('lambda',reports['lambda'])):out[k][t]=float(np.sum(D*v))
        Dend=np.array([[lots[b,z]@D[b,z] for z in range(m.nz)] for b in range(m.nb)])/m.support_mass
        if hh.delta:Dend=hh.survival*Dend+hh.delta*hh.birth*D.sum()
        D=hh.exog_forward(Dend)
    out['metadata']=dict(recipient_share=p,income_cutoff=cut if np.isfinite(cut) else None,
        actual_recipient_mass=mass0/m.support_mass,normalization='aggregate transfer divided by recipient share',
        method='exact clipped Gaussian masses; moving-policy and Young derivatives',T=T)
    return out


def validate_jacobians(modelcase,outpath,T=3,steps=(1e-5,3e-6),columns=None,*,jacobians=None,income_adapter=None,workers=1):
    from household_model import NoiseModel
    m=NoiseModel.load(modelcase) if isinstance(modelcase,(str,Path)) else modelcase
    hh=HouseholdPath(m,T,income_adapter=income_adapter,workers=workers)
    if jacobians is None:result=household_jacobians(hh,verbose=True)
    else:
        result={out:{name:value[:T,:T] for name,value in inputs.items()}
                for out,inputs in jacobians.items() if out!='metadata'}
        result['metadata']=dict(jacobians.get('metadata',{}),validation_horizon=T)
    checks=[]
    baseline={'r':m.r,'transfer':m.transfer,'labor_scale':1.,'eps_beta':0.}
    if 'dividend_income' in result['C']:baseline['dividend_income']=0.
    outputs=tuple(k for k in result if k!='metadata')
    columns=tuple(range(T)) if columns is None else tuple(int(s) for s in columns)
    if any(s<0 or s>=T for s in columns):raise ValueError('Validation column outside horizon')
    def run_input(name,value):
        return hh.run(context_paths={'dividend_income':(value,0.)}) if name=='dividend_income' else hh.run(**{name:value})
    for name,steady in baseline.items():
        for step in steps:
            measured={out:np.empty((T,len(columns))) for out in outputs}
            for column,s in enumerate(columns):
                plus=np.full(T,steady);minus=plus.copy();plus[s]+=step;minus[s]-=step
                fp=run_input(name,plus);fm=run_input(name,minus)
                for out in measured:
                    key='Lambda' if out=='lambda' else out
                    measured[out][:,column]=(fp[key]-fm[key])/(2*step)
            for out in measured:
                selected=result[out][name][:,columns]
                gap=float(np.max(np.abs(measured[out]-selected)))
                scale=float(np.max(np.abs(selected)))
                checks.append(dict(input=name,output=out,step=step,maximum_absolute_gap=gap,
                    maximum_relative_gap=gap/max(scale,1e-12),columns=list(columns),analytic=selected.tolist(),
                    centered=measured[out].tolist()))
            print(f'[analytic HH validation] {name} h={step:g}',flush=True)
    label=str(modelcase) if isinstance(modelcase,(str,Path)) else f"in-memory {type(m).__name__}(key={getattr(m,'key','synthetic')})"
    report=dict(model_case=label,model_input_fingerprint=getattr(m,'input_fingerprint','synthetic'),metadata=result['metadata'],checks=checks,
                maximum_absolute_gap=max(c['maximum_absolute_gap'] for c in checks),
                maximum_relative_gap=max(c['maximum_relative_gap'] for c in checks))
    fine=[c for c in checks if c['step']==min(steps)]
    report['all_passed']=all(c['maximum_relative_gap']<1e-5 or c['maximum_absolute_gap']<1e-8 for c in fine)
    Path(outpath).parent.mkdir(parents=True,exist_ok=True)
    Path(outpath).write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8')
    return report


if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('--case',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True);p.add_argument('--T',type=int,default=3)
    p.add_argument('--build',action='store_true');args=p.parse_args()
    if args.build:
        from household_model import NoiseModel
        save_jacobians(household_jacobians(NoiseModel.load(args.case),args.T,verbose=True),args.output)
    else:validate_jacobians(args.case,args.output,args.T)
