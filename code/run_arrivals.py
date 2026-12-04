# The arrival-rate cells, i.e. income processes with different shock-arrival rates (Figure E.1).
from __future__ import annotations
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import time
import subprocess
import sys

for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ.setdefault(key,'1')
import numpy as np
import pandas as pd
from scipy.io import loadmat
from model_setup import CALIBRATION_DIR,INCOME_DIR,N_BETA,SIGMA,baseline_calibration_path,beta_grid,beta_upper_bound,model_inputs
from scenarios import ScenarioModel,warm_from_main
from integration_compiled import CompiledIncomeIntegration
from integration import impact_derivatives

WORK=Path(__file__).resolve().parents[1]
ROOT=WORK/'results/paper_review/arrivals'
PROCESSES=WORK/INCOME_DIR/'lambda_sweep_estarr'
LAM_ETA0,LAM_EPS0=.237,.073
CHAINS=(('transitory',(.06,.05,.04,.03)),('transitory',(.10,.15,.20,.25,.35,.50)),
        ('persistent',(.15,.10,.05,.025,.01)),('persistent',(.30,.40,.50)))


def tag_of(row):
    return f"income_estarr_h{round(row['lambda_eta']*1000):03d}_e{round(row['lambda_epsilon']*1000):03d}_noise0"


def row_of(sweep,value=None):
    if sweep=='estimated':return dict(sweep=sweep,lambda_eta=LAM_ETA0,lambda_epsilon=LAM_EPS0)
    if sweep=='transitory':return dict(sweep=sweep,lambda_eta=LAM_ETA0,lambda_epsilon=value)
    return dict(sweep=sweep,lambda_eta=value,lambda_epsilon=LAM_EPS0)


def cell(row,previous=None):
    started=time.perf_counter();tag=tag_of(row);case=ROOT/tag
    summary=case/'review_summary.json'
    if summary.exists():return json.loads(summary.read_text())
    inputs=model_inputs(WORK,n_a=800)
    process=PROCESSES/(tag+'.mat')
    d=loadmat(process,squeeze_me=True,struct_as_record=False)['discmodel1']
    P=np.asarray(d.yPtrans,float);P/=P.sum(axis=1,keepdims=True)
    pz=np.asarray(d.yPdist,float).ravel();pz/=pz.sum()
    z=np.exp(np.asarray(d.logyPgrid,float).ravel())
    eps=np.asarray(d.logyTgrid,float).ravel();q=np.asarray(d.yTdist,float).ravel();q/=q.sum()
    norm=(pz@z)*(q@np.exp(eps));base=inputs['aftertax_income']*z[:,None]*np.exp(eps)[None,:]/norm
    nb=N_BETA;beta_max=beta_upper_bound(inputs['r'])
    inputs.update(key=tag,label=f"Arrival rates {row['lambda_eta']}, {row['lambda_epsilon']}",
        beta_weights=np.full(nb,1/nb),P=P,pz=pz,zlev=z,eps=eps,q=q,base=base,
        state_mass=np.full(nb,1/nb)[:,None]*pz[None,:],beta_transition=np.eye(nb),
        eis=1.,delta=0.,labor=False,calibration='two-moment calibration on the linear-noise model')
    inputs['sources']={**inputs['sources'],'arrival_process':str(process)}
    inputs['source_hashes']={**inputs['source_hashes'],'arrival_process':hashlib.sha256(process.read_bytes()).hexdigest()}
    case.mkdir(parents=True,exist_ok=True)
    if previous is None:
        start=json.loads(baseline_calibration_path(WORK).read_text())
        warm_case=WORK/CALIBRATION_DIR/'baseline'/f'sd{SIGMA:g}'
    else:
        start=previous;warm_case=ROOT/previous['tag']

    def build(theta,guess):
        local=dict(inputs)
        local['beta']=beta_grid(theta[0],theta[1],nb,beta_max)
        h=hashlib.sha256()
        for name in ('a','beta','P','pz','base','q'):h.update(np.ascontiguousarray(local[name]).tobytes())
        local['fingerprint']=h.hexdigest()
        m=ScenarioModel(local,SIGMA,16);m.income_adapter=CompiledIncomeIntegration()
        if guess is None:
            guess=ScenarioModel.load(warm_case).c_pts if previous is not None else warm_from_main(m,warm_case)
        m.solve_policy(warm=guess,verbose=False);m.solve_distribution()
        return m

    from calibration import calibrate,moments,targets_of
    theta0=np.array([float(start['beta_mean']),float(start['beta_sd'])])
    calibrated=calibrate(build,theta0,targets_of('baseline'))
    model=calibrated['model']
    model.save(case)
    A=(1+model.r)*model.a+model.transfer
    c1=lam=0.
    for b in range(model.nb):
        for z in range(model.nz):
            out=impact_derivatives(A,base[z],q,model.x_pts[b,z],model.c_pts[b,z],model.D[b,z],model.mu,model.sd)
            c1+=out['C1'];lam+=out['lambda']
    c0=model.impact()
    out=dict(row,calibrated=bool(calibrated['converged']),beta_mean=float(calibrated['theta'][0]),
        beta_sd=float(calibrated['theta'][1]),calibration_iterations=int(calibrated['iterations']),
        start_beta_mean=float(theta0[0]),start_beta_sd=float(theta0[1]),
        **{k:v for k,v in moments(model).items() if k!='assets'},
        tag=tag,sigma=SIGMA,constrained_share_pct=float(lam*100),C1=float(c1),C_ss=c0,
        A_ss=float(np.sum(model.Dend*model.a))/model.support_mass,seconds=time.perf_counter()-started,
        policy_residual=model.diagnostics['policy']['residual'],distribution_residual=model.diagnostics['distribution']['residual'],
        calibration_history=calibrated['history'])
    for pct,field in ((.005,'lnl_0p5pct'),(.01,'lnl_1pct'),(.1,'lnl_10pct')):
        delta=model.annual_gdp*pct;out[field]=float(c1*delta/(model.impact(delta)-c0))
    summary.write_text(json.dumps(out,indent=2,allow_nan=False));print(json.dumps({k:v for k,v in out.items() if k!='calibration_history'}),flush=True)
    return out


def chain(index):
    sweep,values=CHAINS[index]
    previous=json.loads((ROOT/tag_of(row_of('estimated'))/'review_summary.json').read_text())
    answers=[]
    for value in values:
        previous=cell(row_of(sweep,value),previous);answers.append(previous)
    return answers


def export(rows):
    g=pd.DataFrame([{k:v for k,v in r.items() if k!='calibration_history'} for r in rows])
    g.to_csv(ROOT/'lambda_lnl_grid.csv',index=False)


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--jobs',type=int,default=len(CHAINS))
    p.add_argument('--chain',type=int,help='run one chain (used by the parallel launcher)')
    a=p.parse_args()
    ROOT.mkdir(parents=True,exist_ok=True)
    if a.chain is not None:
        chain(a.chain);return
    rows=[cell(row_of('estimated'))]
    def launch(index):
        log=ROOT/f'chain{index}.log'
        with log.open('w') as stream:
            status=subprocess.call([sys.executable,str(Path(__file__).resolve()),'--chain',str(index)],stdout=stream,stderr=subprocess.STDOUT)
        if status:raise RuntimeError(f'chain {index} failed; inspect {log}')
        sweep,values=CHAINS[index]
        return [json.loads((ROOT/tag_of(row_of(sweep,v))/'review_summary.json').read_text()) for v in values]
    with ThreadPoolExecutor(a.jobs) as pool:
        for answers in pool.map(launch,range(len(CHAINS))):rows.extend(answers)
    export(rows)


if __name__=='__main__':main()
