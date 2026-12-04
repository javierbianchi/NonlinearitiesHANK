# Exports the baseline PE results the figures need (cash-on-hand distribution, decomposition, responses, targeted transfers).
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

for _key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_key, "1")

import numpy as np
import pandas as pd

from household_model import NoiseModel
from integration import (policy_intervals, _normal_mass,
    _conditional_consumption, _policy_coefficients)

WORK = Path(__file__).resolve().parents[1]
ROOT = WORK/"results/pe_data"
CASE = WORK/"results/na800/sd0.005"
GDP_USD = 21.54e12/128.579e6


def cash_cdf(model, weights, cash):
    A=(1+model.r)*model.a+model.transfer
    total=0.
    for b in range(model.nb):
        for z in range(model.nz):
            gap=float(cash)-A[:,None]
            if model.sd==0:
                prob=gap >= model.base[z][None,:]
            else:
                v=(np.log(np.maximum(gap,np.finfo(float).tiny)/model.base[z][None,:])-model.mu)/model.sd
                prob=_normal_mass(-8,np.clip(v,-8,8))*(gap>0)
            total+=float(weights[b,z]@(prob@model.q))
    return total


def group_levels(model, delta):
    constrained=unconstrained=0.
    A=(1+model.r)*model.a+model.transfer+delta
    for b in range(model.nb):
        for z in range(model.nz):
            kink=model.x_pts[b,z,0]
            parts=policy_intervals(A,model.base[z],model.x_pts[b,z],model.c_pts[b,z],
                model.mu,model.sd,extra_knots=np.array([kink+delta]))
            value=_conditional_consumption(parts,model.mu,model.sd)
            weight=model.D[b,z,parts["source"]]*model.q[parts["atom"]]
            midpoint=parts["A"]+parts["base"]*np.exp(.5*(parts["log_left"]+parts["log_right"]))
            initial=midpoint <= kink+delta
            constrained+=float(weight[initial]@value[initial])
            unconstrained+=float(weight[~initial]@value[~initial])
    return constrained,unconstrained


def atomic_metrics(model, shock):
    A=(1+model.r)*model.a+model.transfer
    slope=0.;shares=[]
    for b in range(model.nb):
        for z in range(model.nz):
            cash=A[:,None]+model.base[z][None,:]
            s,_,_=_policy_coefficients(cash,model.x_pts[b,z],model.c_pts[b,z])
            slope+=float(model.D[b,z]@(s@model.q))
    c0=model.impact(0)
    records=[]
    for pct in shock:
        delta=model.annual_gdp*pct/100;mass=0.
        for b in range(model.nb):
            for z in range(model.nz):
                event=A[:,None]+model.base[z][None,:]+delta <= model.x_pts[b,z,0]
                mass+=float(model.D[b,z]@(event@model.q))
        nonlinear=model.impact(delta)-c0 if delta else 0.
        records.append(dict(shock_pct=pct, nonlinear=100/model.annual_gdp*nonlinear,
            linear=100/model.annual_gdp*slope*delta,constrained_share_pct=100*mass))
    return pd.DataFrame(records)


def prepare(model, data, force=False):
    data.mkdir(parents=True,exist_ok=True)
    responses=pd.read_csv(CASE/"impact_responses.csv")
    shares=pd.read_csv(CASE/"constrained_share.csv")
    metadata=json.loads((CASE/"metadata.json").read_text())
    responses.to_csv(data/"baseline_responses.csv",index=False)
    shares.to_csv(data/"baseline_constrained_share.csv",index=False)
    if force or not (data/"decomposition.csv").exists():
        con0,unc0=group_levels(model,0)
        rows=[]
        for _,r in responses.iterrows():
            pct=float(r.shock_pct);delta=model.annual_gdp*pct/100
            if delta:con,unc=group_levels(model,delta)
            else:con,unc=con0,unc0
            dcon,dunc=con-con0,unc-unc0
            linear=metadata["C1"]*delta;nl=dcon+dunc
            semi=metadata["lambda_zero"]*delta+dunc
            hybrid=dcon+(metadata["C1"]-metadata["lambda_zero"])*delta
            if abs(100/model.annual_gdp*nl-r.nonlinear)>1e-9:
                raise RuntimeError("Group integration and canonical nonlinear response disagree")
            rows.append(dict(shock_pct=pct,linear=linear,nonlinear=nl,seminonlinear=semi,
                hybrid=hybrid,gap_constrained=semi-nl,gap_unconstrained=linear-semi))
            if len(rows)%15==0:print(f"[PE export] decomposition {len(rows)}/{len(responses)}",flush=True)
        pd.DataFrame(rows).to_csv(data/"decomposition.csv",index=False)
    if force or not (data/"mpc_histogram.csv").exists():
        edges=np.linspace(-.02,1.02,61);hist=np.zeros(len(edges)-1)
        A=(1+model.r)*model.a+model.transfer
        for b in range(model.nb):
            for z in range(model.nz):
                p=policy_intervals(A,model.base[z],model.x_pts[b,z],model.c_pts[b,z],model.mu,model.sd)
                mass=_normal_mass((p["log_left"]-model.mu)/model.sd,(p["log_right"]-model.mu)/model.sd)
                weight=model.D[b,z,p["source"]]*model.q[p["atom"]]*mass
                hist+=np.histogram(p["slope"],bins=edges,weights=weight)[0]
        if abs(hist.sum()-model.support_mass)>1e-10:raise RuntimeError("MPC histogram loses probability")
        pd.DataFrame(dict(bin_left=edges[:-1],bin_right=edges[1:],share=hist)).to_csv(data/"mpc_histogram.csv",index=False)
    if force or not (data/"cash_distribution.csv").exists():
        b=int(np.searchsorted(np.cumsum(model.beta_weights),.5));weights=np.zeros_like(model.D)
        weights[b]=model.D[b]/model.D[b].sum()
        edges=np.arange(0,130001,5000.)/(GDP_USD/4)
        cdf=np.array([cash_cdf(model,weights,x) for x in edges])
        pd.DataFrame(dict(dollar_left=np.arange(0,130000,5000.),
            mass=np.diff(cdf))).to_csv(data/"cash_distribution.csv",index=False)
        (data/"cash_distribution_metadata.json").write_text(json.dumps(dict(
            median_beta_index=b,tail_over125k=1-cdf[25],dollars_per_model_unit=GDP_USD/4),indent=2))
    if force or not (data/"fd_windows.csv").exists():
        rows=[];f0=model.impact(0)
        for h in np.geomspace(4e-6,.04,17):
            fm2,fm,fp,fp2=[model.impact(j*h) for j in (-2,-1,1,2)]
            d2=(fp-2*f0+fm)/h**2;d22=(fp2-2*f0+fm2)/(4*h*h)
            rows.append(dict(h_model=h,h_annual_gdp=h/model.annual_gdp,
                fd2_richardson=(4*d2-d22)/3,fd3=(fp2-2*fp+2*fm-fm2)/(2*h**3),
                analytic2=metadata["C2"],analytic3=metadata["C3"]))
        pd.DataFrame(rows).to_csv(data/"fd_windows.csv",index=False)
    if (data/"no_noise/model_metadata.json").exists() and (force or not (data/"no_noise_responses.csv").exists()):
        no_noise=NoiseModel.load(data/"no_noise")
        atomic_metrics(no_noise,np.unique(np.r_[responses.shock_pct,shares.shock_pct])).to_csv(data/"no_noise_responses.csv",index=False)
    return responses,shares,metadata


def eligible_consumption(model,cutoff,delta):
    A=(1+model.r)*model.a+model.transfer+delta;answer=0.
    for b in range(model.nb):
        for z in range(model.nz):
            p=policy_intervals(A,model.base[z],model.x_pts[b,z],model.c_pts[b,z],model.mu,model.sd)
            p['log_right']=np.minimum(p['log_right'],np.log(cutoff/p['base']))
            keep=p['log_right']>p['log_left']
            p={k:(v[keep] if isinstance(v,np.ndarray) else v) for k,v in p.items()}
            values=_conditional_consumption(p,model.mu,model.sd)
            answer+=float((model.D[b,z,p['source']]*model.q[p['atom']])@values)
    return answer


def prepare_targeting(model,data,force=False):
    from household_jacobian import targeted_transfer_impulse
    path=data/'targeting_responses.csv'
    if path.exists() and not force:return
    response=pd.read_csv(data/'baseline_responses.csv');rows=[];metadata=[]
    for p in (1.,.5,.2):
        impulse=targeted_transfer_impulse(model,p,T=1);meta=impulse['metadata'];metadata.append(meta)
        cutoff=meta['income_cutoff'];c0=eligible_consumption(model,cutoff,0) if cutoff is not None else 0.
        for i,r in response.iterrows():
            x=float(r.shock_pct);delta=model.annual_gdp*x/100
            nl=float(r.nonlinear) if p==1 else 100/model.annual_gdp*(eligible_consumption(model,cutoff,delta/p)-c0)
            rows.append(dict(shock_pct=x,recipient_share=p,linear=impulse['C'][0]*x,nonlinear=nl,
                ratio=impulse['C'][0]*x/nl if nl else 1.))
            if i%20==0:print(f'[PE targeting] recipients {p:g}: {i}/{len(response)}',flush=True)
    pd.DataFrame(rows).to_csv(path,index=False)
    (data/'targeting_metadata.json').write_text(json.dumps(dict(
        model_case=str(CASE),recipients=metadata,eligibility='actual current persistent*atom*continuous-noise income',
        membership_fixed_at_date_zero=True,total_transfer_fixed=True,parameter_recalibration=False),indent=2)+'\n')


def prepare_targeting_by_share(model,data,force=False):
    from household_jacobian import targeted_transfer_impulse
    path=data/'pe_lnl_by_recipient_share.csv'
    if path.exists() and not force:return
    delta=model.annual_gdp*.01;rows=[]
    for p in np.linspace(.1,1.,10):
        j=targeted_transfer_impulse(model,float(p),T=1);cut=j['metadata']['income_cutoff']
        if cut is None:change=model.impact(delta)-model.impact(0)
        else:change=eligible_consumption(model,cut,delta/p)-eligible_consumption(model,cut,0)
        linear=float(j['C'][0])*delta
        rows.append(dict(recipient_share=float(p),size_pct=.01,pe_lnl_10=linear/change,
            pe_linear_model=linear,pe_nonlinear_model=change,
            income_cutoff=cut,actual_recipient_mass=j['metadata']['actual_recipient_mass']))
    pd.DataFrame(rows).to_csv(path,index=False)


def main():
    p=argparse.ArgumentParser(description="")
    p.add_argument("--prepare-only",action="store_true",help="accepted for compatibility; data are always only prepared")
    p.add_argument("--force-data",action="store_true");p.add_argument('--targeting',action='store_true');args=p.parse_args()
    ROOT.mkdir(parents=True,exist_ok=True);data=ROOT;model=NoiseModel.load(CASE)
    if args.targeting:
        prepare_targeting(model,data,args.force_data)
        prepare_targeting_by_share(model,data,args.force_data)
        return
    prepare(model,data,args.force_data)

if __name__=="__main__":main()
