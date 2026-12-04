# Responses and Taylor coefficients for each scenario (Figure 2(b), E.5).
from __future__ import annotations
import argparse
import hashlib
import json
import os
import time
for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ.setdefault(key,'1')
import numpy as np
import pandas as pd
import integration as I
from household_model import NoiseModel
from scenarios import ScenarioModel
from transition_paths import HouseholdPath
from integration_compiled import CompiledIncomeIntegration
from labor import CompiledLaborAdapter
from household_jacobian import household_jacobians,load_jacobians
from export_pe_paper_figures import WORK,ROOT,CASE

KEYS=('baseline','repA1','repA4','stochbeta','mort','halftr','ndl','labor','ars')
HIGHER_ORDER='recursion'
SS=WORK/'results/paper_review/scenarios'
EXTRA={'arrival_e250':WORK/'results/paper_review/arrivals/income_estarr_h237_e250_noise0'}
DATA=ROOT/'scenarios'


def case_of(key):
    if key=='baseline':return CASE
    return EXTRA.get(key) or SS/key


def household(m):
    q=np.asarray(m.q);base=np.asarray(m.base)
    positive=not getattr(m,'labor',False) and not np.any((base==0)&(q>0))
    adapter=(CompiledLaborAdapter(nodes=m.nodes) if getattr(m,'labor',False) else
             CompiledIncomeIntegration() if positive else getattr(m,'income_adapter',None))
    workers=8 if getattr(adapter,'supports_threads',False) else 1
    return HouseholdPath(m,4,income_adapter=adapter,workers=workers),positive,adapter,workers


def check_budget(key):
    case=case_of(key)
    m=NoiseModel.load(case) if key=='baseline' else ScenarioModel.load(case)
    hh,_,_,_=household(m);zero=hh.run();rows=[]
    for x in (1.,10.):
        delta=m.annual_gdp*x/100;out=hh.one_shot(delta)
        C=(out['C']-zero['C'])/m.support_mass;A=out['A']-zero['A'];lag=np.r_[0.,A[:-1]]
        wage=(out['wage_income']-zero['wage_income'])/m.support_mass if 'wage_income' in out else np.zeros(4)
        transfer=np.r_[delta,0.,0.,0.]
        available=(1-getattr(m,'delta',0.))*(1+m.r)*lag
        residual=C+A-available-wage-transfer
        rows.append(dict(shock_pct=x,maximum_absolute_residual=float(abs(residual).max()),residuals=residual.tolist()))
    report=dict(key=key,model_case=str(case),checks=rows,
        identity='consumption + end assets = surviving lag assets times gross return + transfer + labor income',
        all_passed=all(r['maximum_absolute_residual']<5e-9 for r in rows))
    (DATA/key/'budget_checks.json').write_text(json.dumps(report,indent=2)+'\n')
    if not report['all_passed']:raise RuntimeError(f'Annual response budget check failed for {key}: {rows}')
    return report


def coefficients(m,hh):
    total={key:0. for key in ('C1','C2','C3')};A=(1+m.r)*m.a+m.transfer;zero_notes=[]
    if getattr(m,'labor',False):return total
    for b in range(m.nb):
        for z in range(m.nz):
            base,q=hh._state(m.base,b,z),hh._state(m.q,b,z)
            positive=(base>0)&(q>0);zero=float(q[(base==0)&(q>0)].sum())
            if np.any(positive):
                d=I.impact_derivatives(A,base[positive],q[positive],m.x_pts[b,z],m.c_pts[b,z],m.D[b,z],m.mu,m.sd)
                for key in total:total[key]+=d[key]
            if zero:
                xp=m.x_pts[b,z];j=np.clip(np.searchsorted(xp,A,side='right')-1,0,m.na-2)
                gap=np.minimum(abs(A-xp[j]),abs(A-xp[j+1]));mass=m.D[b,z]>0
                if np.any((gap==0)&mass):raise ValueError('Ordinary Taylor coefficient does not exist for a zero-income atom exactly on a PL knot')
                slope,_,_=I._policy_coefficients(A,xp,m.c_pts[b,z])
                total['C1']+=float(m.D[b,z]@slope)*zero*m.support_mass
                zero_notes.append(dict(beta_index=b,state_index=z,zero_atom_probability=zero,
                    minimum_cash_distance_to_policy_knot=float(gap[mass].min()) if np.any(mass) else None,
                    higher_pointwise_derivatives=0.,
                    scope='ordinary derivatives away from deterministic atom/knot coincidences; no continuous density for the true zero-income atom'))
    if zero_notes:total['zero_income_notes']=zero_notes
    return total


def compute(key,force=False):
    started=time.perf_counter();case=case_of(key)
    if not (case/'model_metadata.json').exists():raise FileNotFoundError(f'Scenario not yet solved: {key}')
    fingerprint=hashlib.sha256((case/'model.npz').read_bytes()).hexdigest()
    out=DATA/key;out.mkdir(parents=True,exist_ok=True)
    if not force and (out/'metadata.json').exists():
        old=json.loads((out/'metadata.json').read_text())
        same_method=key=='labor' or old.get('coefficients',{}).get('higher_order_method')==HIGHER_ORDER
        if old.get('model_sha256')==fingerprint and (out/'responses.csv').exists() and same_method:return old
    m=NoiseModel.load(case) if key=='baseline' else ScenarioModel.load(case)
    hh,use_fast,adapter,workers=household(m)
    zero=hh.run();C0=zero['C'];C_ss=float(C0[0])
    if key=='baseline':
        jpath=WORK/'results/paper_review/household_jacobian_baseline_800_T200.npz'
        J=load_jacobians(jpath)['C']['transfer'][:4,:4]
    else:J=household_jacobians(hh,inputs=('transfer',))['C']['transfer']
    coef=coefficients(m,hh)
    if getattr(m,'labor',False):coef['C1']=float(J[0,0]);coef['C2']=coef['C3']=None
    elif abs(coef['C1']-J[0,0])>2e-10:raise RuntimeError(f'Impact coefficient and analytic Jacobian disagree for {key}')
    knot={'C2':coef['C2'],'C3':coef['C3']}
    coef['higher_order_method']=HIGHER_ORDER if coef['C2'] is not None else None
    if HIGHER_ORDER=='recursion' and coef['C2'] is not None:
        from recursion_higher import recursion_coefficients
        rec=recursion_coefficients(m);gap=abs(rec['C1']/coef['C1']-1)
        coef.update(C2_knot=knot['C2'],C3_knot=knot['C3'],recursion=rec,recursion_C1_relative_gap=gap)
        if gap<=.05:coef.update(C2=rec['C2'],C3=rec['C3'])
        else:
            coef['recursion_fallback']=f'knot formula: recursion C1 {rec["C1"]:.6g} vs exact {coef["C1"]:.6g}'
    shocks=pd.read_csv(CASE/'impact_responses.csv').shock_pct.to_numpy();rows=[]
    for i,x in enumerate(shocks):
        delta=m.annual_gdp*float(x)/100
        c=hh.one_shot(delta)['C']-C0 if delta else np.zeros(4)
        linear=J[:,0]*delta;C1=coef['C1']*delta
        C2=C1+.5*coef['C2']*delta**2 if coef['C2'] is not None else np.nan
        C3=C2+coef['C3']*delta**3/6 if coef['C3'] is not None else np.nan
        K2=C1+.5*knot['C2']*delta**2 if knot['C2'] is not None else np.nan
        K3=K2+knot['C3']*delta**3/6 if knot['C3'] is not None else np.nan
        rows.append(dict(shock_pct=x,delta_model=delta,impact_linear=100/m.annual_gdp*linear[0],
            impact_nonlinear=100/m.annual_gdp*c[0],annual_linear_pct=100*linear.mean()/C_ss,
            annual_nonlinear_pct=100*c.mean()/C_ss,second_order=100/m.annual_gdp*C2,
            third_order=100/m.annual_gdp*C3,
            impact_ratio=linear[0]/c[0] if x else 1.,annual_ratio=linear.mean()/c.mean() if x else 1.,
            second_ratio=C2/c[0] if x else 1.,third_ratio=C3/c[0] if x else 1.,
            second_ratio_knot=K2/c[0] if x else 1.,third_ratio_knot=K3/c[0] if x else 1.))
        if i%20==0:print(f'[PE scenario curve] {key} {i}/{len(shocks)} {time.perf_counter()-started:.1f}s',flush=True)
    pd.DataFrame(rows).to_csv(out/'responses.csv',index=False)
    meta=dict(key=key,model_case=str(case),model_sha256=fingerprint,n_a=int(m.na),sigma=float(m.sd),
        nodes=int(m.nodes),interpolation='linear',coefficients=coef,C_ss=C_ss,
        method='unanticipated date-zero transfer; all-knot continuous-noise Young transport; first four quarters',
        integration_method=('all-knot Gaussian GL for labor consumption and transport;16/32 node checks' if getattr(m,'labor',False)
            else 'exact normal mass and first moments for linear consumption and Young transport'),
        linear_method='analytic moving-knot fake-news household Jacobian',parameter_recalibration=False,
        fused_affine_operator=use_fast,integration_backend=type(adapter).__name__,state_workers=workers,
        source_arrays_unchanged=fingerprint==hashlib.sha256((case/'model.npz').read_bytes()).hexdigest(),
        seconds=time.perf_counter()-started)
    (out/'metadata.json').write_text(json.dumps(meta,indent=2,allow_nan=False)+'\n')
    return meta


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--keys',nargs='*',choices=KEYS+tuple(EXTRA))
    p.add_argument('--force',action='store_true')
    p.add_argument('--budget',action='store_true')
    p.add_argument('--higher-order',choices=('recursion','knot'),default='recursion')
    a=p.parse_args();DATA.mkdir(parents=True,exist_ok=True);HIGHER_ORDER=a.higher_order
    for key in a.keys or ():compute(key,a.force)
    if a.budget:
        for key in a.keys or ():check_budget(key)
