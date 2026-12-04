# Main GE runner. For each closure (baseline, FTPL, …) and transfer size, it computes the linear (Jacobian) response and the nonlinear one.
from __future__ import annotations
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import time

for _key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ.setdefault(_key,'1')
import numpy as np
import pandas as pd
from scipy.optimize import brentq
from scipy.special import ndtr

from household_model import NoiseModel
from transition_paths import HouseholdPath,GEAdapter

WORK=Path(__file__).resolve().parents[1]
REVIEW=WORK/'results/paper_review'
DEFAULT_ROOT=REVIEW/'revised_results'
CURVE_SIZES=[.0005,.0025,.005,.01,.025,.05,.1]


def atomic_json(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    temporary=path.with_suffix(path.suffix+'.tmp')
    temporary.write_text(json.dumps(value,indent=2,allow_nan=False),encoding='utf-8')
    os.replace(temporary,path)


def atomic_csv(path,frame):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    temporary=path.with_suffix(path.suffix+'.tmp');frame.to_csv(temporary,index=False);os.replace(temporary,path)


def file_hash(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def income_cutoff(model,share):
    share=float(share)
    if not 0<share<=1:raise ValueError('Recipient share must be in(0,1]')
    base=np.asarray(model.base)
    if base.ndim!=2:raise ValueError('Targeting expects persistent-state by atom income mixture')
    pz=np.asarray(model.pz);q=np.asarray(model.q)
    low=float(np.min(base)*np.exp(model.mu-8*model.sd))
    high=float(np.max(base)*np.exp(model.mu+8*model.sd))
    if share==1:return high
    support=ndtr(8)-ndtr(-8)
    if model.sd<=0:raise ValueError('Continuous targeting requires positive noise')
    def cdf(log_cut):
        u=(log_cut-np.log(base)-model.mu)/model.sd
        mass=np.maximum(ndtr(np.clip(u,-8,8))-ndtr(-8),0)
        return float(pz@(mass@q))/support
    return float(np.exp(brentq(lambda log_cut:cdf(log_cut)-share,np.log(low),np.log(high),xtol=1e-13)))


def load_household(case,T,labor=False,workers=8):
    metadata=json.loads((Path(case)/'model_metadata.json').read_text())
    if metadata.get('model_class')=='ScenarioModel':
        from scenarios import ScenarioModel
        model=ScenarioModel.load(case)
    else:model=NoiseModel.load(case)
    if getattr(model,'labor',False):
        from labor import CompiledLaborAdapter
        hh=HouseholdPath(model,T=T,income_adapter=CompiledLaborAdapter(),workers=workers)
    else:
        from integration_compiled import CompiledIncomeIntegration
        hh=HouseholdPath(model,T=T,income_adapter=CompiledIncomeIntegration(),workers=workers)
    return model,hh


def get_jacobians(hh,path):
    from household_jacobian import household_jacobians
    path=Path(path)
    from household_jacobian import PAPER_JACOBIAN
    supplied=PAPER_JACOBIAN
    if getattr(hh.m,'labor',False):supplied=REVIEW/'household_jacobian_labor_800_T200.npz'
    canonical_key='labor' if getattr(hh.m,'labor',False) else 'baseline'
    if not path.exists() and hh.m.na==800 and hh.T==200 and supplied.exists() and getattr(hh.m,'key','baseline')==canonical_key:
        from household_jacobian import load_jacobians
        return load_jacobians(supplied)
    if path.exists():
        with np.load(path) as saved:
            data={}
            for key in saved.files:
                output,input_name=key.split('__',1)
                data.setdefault(output,{})[input_name]=saved[key].copy()
        data['metadata']=json.loads(path.with_suffix('.json').read_text())
        return data
    data=household_jacobians(hh,T=hh.T)
    path.parent.mkdir(parents=True,exist_ok=True)
    arrays={f'{out}__{inp}':value for out,inputs in data.items() if out!='metadata' for inp,value in inputs.items()}
    np.savez_compressed(path,**arrays);atomic_json(path.with_suffix('.json'),data.get('metadata',{}))
    return data


def parameters(spec,model):
    labor=spec['labor']=='household'
    out=dict(Y_ss=float(getattr(model,'Y_ss',1.)),tau=.274,kappa=spec['kappa'],phi_pi=1.5,
        rho_fiscal=spec['fiscal_rho'],bond_type=spec['bond'],monetary_policy=spec['monetary'],
        debt_mode='fiscal_rule',nominal_rigidity=spec['rigidity'],wage_setting=spec['labor'],
        frisch=float(getattr(model,'frisch',1.)),eis=float(getattr(model,'eis',1.)),
        beta_pc=float(np.mean(model.beta)))
    if labor:out.update(endogenous_labor=True,chi=float(model.chi))
    return out


def one_shock(T,key,amplitude,targeting=None):
    values=np.zeros(T);values[0]=float(amplitude)
    shocks={key:values}
    if targeting is not None:shocks['targeting']=targeting
    return shocks


class GePaperRunner:
    def __init__(self,root,model_case,T=200,tolerance=1e-8,workers=8,broyden=False):
        self.root=Path(root);self.case=Path(model_case);self.T=int(T);self.tolerance=float(tolerance)
        self.workers=int(workers)
        self.broyden=bool(broyden)
        self.model,self.hh=load_household(self.case,self.T,workers=workers)
        self.Jhh=None;self.errors=[]
        self.root.mkdir(parents=True,exist_ok=True)
        names=['transition_paths.py','integration.py','integration_compiled.py',
            'household_jacobian.py','run_ge_paper.py']
        if getattr(self.model,'labor',False):names+=['labor.py']
        self.startup_source_hashes={name:file_hash(WORK/'code'/name) for name in names}

    def jacobians(self):
        if self.Jhh is None:
            key=getattr(self.model,'key','baseline')
            tag=hashlib.sha256((file_hash(self.case/'model.npz')+file_hash(self.case/'model_metadata.json')).encode()).hexdigest()[:12]
            self.Jhh=get_jacobians(self.hh,self.root/f'GE/jacobians/{key}_na{self.model.na}_T{self.T}_{tag}.npz')
        return self.Jhh

    def fingerprint(self,adapter,tag):
        source={'model':file_hash(self.case/'model.npz'),'model_metadata':file_hash(self.case/'model_metadata.json'),
            'source_hashes_at_process_start':self.startup_source_hashes,'T':self.T,
            'parameters':adapter.p,'tag':tag,'broyden':self.broyden}
        return hashlib.sha256(json.dumps(source,sort_keys=True).encode()).hexdigest()

    def solve_family(self,adapter,slug,sizes,shock_key,amplitude_factor=4.,targeting=None,kind='transfer'):
        jhh=self.jacobians()
        reference_size=.001
        reference_shocks=one_shock(self.T,shock_key,amplitude_factor*reference_size,targeting)
        direct=None
        if targeting is not None:
            from household_jacobian import targeted_transfer_impulse
            impulse=targeted_transfer_impulse(self.hh,targeting['recipient_share'],T=self.T,cutoff=targeting['income_cutoff'])
            direct={key:impulse[key] for key in ('C','A','lambda')}
        linear=adapter.linear_solution(reference_shocks,jhh,household_shock_derivatives=direct)
        J=linear['jacobian'];warm={};rows=[];known={}
        family=self.root/'GE/cases'/slug
        if family.exists():
            for prior in family.glob(kind+'_*/metadata.json'):
                try:
                    meta=json.loads(prior.read_text());old_size=float(meta['summary']['size_pct'])
                    with np.load(prior.with_name('paths.npz')) as saved:old_u=saved['U'].copy()
                    if meta.get('success') and old_u.shape==adapter.U_ss.shape:known[old_size]=old_u
                except (OSError,KeyError,ValueError):pass
        for size in sorted(set(float(x) for x in sizes if abs(x)>1e-15),key=lambda x:(x<0,abs(x))):
            sign=1 if size>0 else -1
            tag=f'{slug}_{kind}_{size:+.12g}'
            fingerprint=self.fingerprint(adapter,tag)
            case=self.root/'GE/cases'/slug/(kind+'_'+format(size,'.12g').replace('-','m'))
            meta_path=case/'metadata.json';arrays_path=case/'paths.npz'
            if meta_path.exists() and arrays_path.exists():
                meta=json.loads(meta_path.read_text())
                if meta.get('fingerprint')==fingerprint and meta.get('success'):
                    with np.load(arrays_path) as arrays:
                        warm[sign]=(size,arrays['U'].copy())
                    rows.append(meta['summary']);print('[GE resume]',tag,flush=True);continue
                if meta.get('success'):
                    with np.load(arrays_path) as arrays:
                        if arrays['U'].shape==adapter.U_ss.shape:warm[sign]=(size,arrays['U'].copy())
            shocks=one_shock(self.T,shock_key,amplitude_factor*size,targeting)
            ratio=size/reference_size
            initial=adapter.U_ss+ratio*linear['U_deviation']
            initial_source='analytic linear solution'
            if sign in warm:
                old_size,old_U=warm[sign]
                initial=adapter.U_ss+(old_U-adapter.U_ss)*size/old_size
                initial_source='rescaled previous revised solution'
            if size in known:initial=known[size].copy();initial_source='same-size previously converged revised solution'
            else:
                side=sorted([s for s in known if s*size>0],key=abs)
                lower=[s for s in side if abs(s)<abs(size)]
                upper=[s for s in side if abs(s)>abs(size)]
                pair=None
                if lower and upper:pair=(lower[-1],upper[0])
                elif len(lower)>=2:pair=(lower[-2],lower[-1])
                if pair:
                    lo,hi=pair
                    initial=known[lo]+(size-lo)/(hi-lo)*(known[hi]-known[lo])
                    initial_source='interpolation or extrapolation of revised solved neighbors as warm guess only'
            started=time.perf_counter()
            print('[GE case]',tag,flush=True)
            solution=adapter.solve(shocks,jacobians=J,initial_guess=initial,tol=self.tolerance,broyden=self.broyden)
            nl=solution['paths']
            lin={key:ratio*np.asarray(value) for key,value in linear['path_deviations'].items()}
            ss={'Y':adapter.Y_ss,'C':adapter.C_ss,'A':adapter.B_ss,'B':adapter.B_ss,
                'r':adapter.r_ss,'r_ante':adapter.r_ss,'i':adapter.r_ss,'pi':0.,'N':adapter.Y_ss,'W':1.,'Tr':adapter.Tr_ss}
            arrays={'U':solution['U']}
            for key,value in nl.items():
                if isinstance(value,np.ndarray) and value.shape==(self.T,):arrays['nl__'+key]=value
            for key,value in lin.items():arrays['lin__'+key]=value
            case.mkdir(parents=True,exist_ok=True);np.savez_compressed(arrays_path,**arrays)
            cy=nl['Y']-adapter.Y_ss
            ly=lin['Y']
            summary=dict(scenario=slug,kind=kind,size_pct=size,x_pct=100*size,
                transfer0_lin=amplitude_factor*size if kind=='transfer' else np.nan,
                transfer0_nl=amplitude_factor*size if kind=='transfer' else np.nan,
                impact_c0_lin=float(ly[0]),impact_c0_nl=float(cy[0]),
                annual_c4_lin=float(np.sum(ly[:4])),annual_c4_nl=float(np.sum(cy[:4])),
                annual_output_model=4*adapter.Y_ss,
                impact_c0_share_annual_gdp_lin=float(ly[0]/(4*adapter.Y_ss)),
                impact_c0_share_annual_gdp_nl=float(cy[0]/(4*adapter.Y_ss)),
                annual_c4_share_annual_gdp_lin=float(np.sum(ly[:4])/(4*adapter.Y_ss)),
                annual_c4_share_annual_gdp_nl=float(np.sum(cy[:4])/(4*adapter.Y_ss)),
                impact_y_lin=float(ly[0]),impact_y_nl=float(cy[0]),
                r_ante_impact_lin=float(400*lin['r_ante'][0]),
                r_ante_impact_nl=float(400*(nl['r_ante'][0]-adapter.r_ss)),
                r_ante_avg1y_lin=float(400*np.mean(lin['r_ante'][:4])),
                r_ante_avg1y_nl=float(400*np.mean(nl['r_ante'][:4]-adapter.r_ss)),
                maximum_target_residual=solution['residual'],maximum_goods_market_residual=float(np.max(abs(nl['goods_mkt']))),
                nonlinear_iterations=solution['iterations'],seconds=time.perf_counter()-started,
                source_case=str(case.resolve()))
            json_summary={k:(None if isinstance(v,float) and not np.isfinite(v) else v) for k,v in summary.items()}
            atomic_json(meta_path,dict(success=True,fingerprint=fingerprint,summary=json_summary,
                steady_state=ss,parameters=adapter.p,linear_target_residual=linear.get('linear_target_residual'),
                household_diagnostics=nl.get('diagnostics'),solver_history=solution['history'],
                source_hashes_at_process_start=self.startup_source_hashes,
                nonlinear_method=solution.get('method'),residual_evaluations=solution.get('residual_evaluations'),
                broyden_updates=solution.get('broyden_updates'),broyden_resets=solution.get('broyden_resets'),
                initial_guess_source=initial_source,
                linear_arrays_are_deviations=True,nonlinear_arrays_are_levels=True))
            if abs(size-.01)<1e-12 and kind=='transfer' and slug in ('ge1_baseline','ge5_ftpl'):
                frame={'quarter':np.arange(self.T)}
                for key in ('Y','C','r_ante','pi','i','N','B'):
                    if key in nl and key in lin:
                        frame[key+'_lin']=lin[key];frame[key+'_nl']=nl[key]-ss[key]
                atomic_csv(self.root/f'GE/outputs_ge_scenarios/{slug}_irf_1pct.csv',pd.DataFrame(frame))
            warm[sign]=(size,solution['U']);rows.append(json_summary)
            known[size]=solution['U'].copy()
            atomic_csv(case.parent/(kind+'_completed.csv'),pd.DataFrame(rows).sort_values('size_pct'))
        return pd.DataFrame(rows).sort_values('size_pct')

    def adaptive_family(self,adapter,slug,sizes,shock_key,amplitude_factor=4.,targeting=None,kind='transfer',max_depth=2,relative_tolerance=.005):
        values=sorted(set(map(float,sizes)));checks=[]
        frame=self.solve_family(adapter,slug,values,shock_key,amplitude_factor,targeting,kind)
        intervals=list(zip(values[:-1],values[1:]))
        for depth in range(max_depth):
            if not intervals:break
            mids=[.5*(left+right) for left,right in intervals]
            frame=self.solve_family(adapter,slug,sorted(set(frame.size_pct)|set(mids)),shock_key,amplitude_factor,targeting,kind)
            next_intervals=[]
            for left,right in intervals:
                mid=.5*(left+right)
                low=frame.loc[np.isclose(frame.size_pct,left,rtol=0,atol=1e-13)].iloc[0]
                high=frame.loc[np.isclose(frame.size_pct,right,rtol=0,atol=1e-13)].iloc[0]
                actual=frame.loc[np.isclose(frame.size_pct,mid,rtol=0,atol=1e-13)].iloc[0]
                predicted=.5*(low.impact_c0_nl+high.impact_c0_nl)
                error=abs(predicted-actual.impact_c0_nl)/max(abs(actual.impact_c0_nl),1e-12)
                lowratio=low.impact_c0_lin/low.impact_c0_nl;highratio=high.impact_c0_lin/high.impact_c0_nl
                actualratio=actual.impact_c0_lin/actual.impact_c0_nl
                ratio_error=abs(.5*(lowratio+highratio)-actualratio)
                accepted=error<=relative_tolerance and ratio_error<=relative_tolerance
                checks.append(dict(left=left,mid=mid,right=right,depth=depth+1,
                    relative_response_error=float(error),absolute_ratio_error=float(ratio_error),accepted=bool(accepted)))
                if not accepted:next_intervals.extend(((left,mid),(mid,right)))
            intervals=next_intervals
        report=dict(initial_sizes=list(map(float,sizes)),solved_sizes=frame.size_pct.tolist(),
            interpolation='straight lines between actual solved points; no plot smoothing',
            midpoint_checks=checks,relative_response_tolerance=relative_tolerance,absolute_ratio_tolerance=relative_tolerance,
            unresolved_intervals=[list(v) for v in intervals],all_tested_intervals_passed=not intervals)
        atomic_json(self.root/f'GE/curve_checks/{slug}_{kind}.json',report)
        return frame

    def scenario(self,spec,sizes,adaptive=False):
        if spec['labor']=='household' and not getattr(self.model,'labor',False):
            labor=GePaperRunner(self.root,REVIEW/'scenarios/labor',self.T,self.tolerance,self.workers,self.broyden)
            return labor.scenario(spec,sizes,adaptive)
        adapter=GEAdapter(self.hh,parameters(spec,self.model))
        function=self.adaptive_family if adaptive else self.solve_family
        frame=function(adapter,spec['id'],sizes,'fiscal',amplitude_factor=4*adapter.Y_ss)
        atomic_csv(self.root/f"GE/outputs_ge_scenarios/{spec['id']}__experiment_summary.csv",frame)
        if spec['id'] in ('ge6_flex_union','ge7_flex_hh'):
            atomic_csv(self.root/f"GE/outputs_ge_scenarios/{spec['id']}_real_rate_impact.csv",frame)
        return frame

    def targeted(self,spec,shares,sizes,adaptive=False):
        frames=[]
        for share in shares:
            cutoff=income_cutoff(self.model,share)
            target=dict(recipient_share=float(share),income_cutoff=cutoff,date=0)
            if abs(float(share)-1)<1e-14:
                baseline_path=self.root/f"GE/outputs_ge_scenarios/{spec['id']}__experiment_summary.csv"
                baseline=pd.read_csv(baseline_path) if baseline_path.exists() else pd.DataFrame()
                covered=not baseline.empty and all(np.isclose(baseline.size_pct,size,rtol=0,atol=1e-13).any() for size in sizes)
                if covered:
                    frame=baseline[(baseline.size_pct>=min(sizes)-1e-13)&(baseline.size_pct<=max(sizes)+1e-13)].copy()
                    frame['reused_uniform_baseline']=True
                else:
                    adapter=GEAdapter(self.hh,parameters(spec,self.model))
                    function=self.adaptive_family if adaptive else self.solve_family
                    frame=function(adapter,spec['id'],sizes,'fiscal',amplitude_factor=4*adapter.Y_ss).copy()
            else:
                adapter=GEAdapter(self.hh,parameters(spec,self.model))
                slug='ge_target_p'+format(float(share),'.3g')
                function=self.adaptive_family if adaptive else self.solve_family
                frame=function(adapter,slug,sizes,'fiscal',targeting=target)
            frame['recipient_share']=float(share);frame['recipient_share_pct']=100*float(share)
            frame['income_cutoff']=cutoff;frames.append(frame)
        result=pd.concat(frames,ignore_index=True)
        target_path=self.root/'targeting_share_comparison/ge_targeting_share_comparison.csv'
        stored=result
        if target_path.exists():
            prior=pd.read_csv(target_path)
            stored=pd.concat([prior,result],ignore_index=True).drop_duplicates(['recipient_share','size_pct'],keep='last')
        atomic_csv(target_path,stored.sort_values(['recipient_share','size_pct']))
        return result

    def recipient_shares(self,spec):
        rows=[]
        for share in np.arange(1,11)/10:
            frame=self.targeted(spec,[share],[.01])
            chosen=frame[np.isclose(frame.recipient_share,share)&np.isclose(frame.size_pct,.01)]
            if len(chosen)!=1:raise RuntimeError('Recipient-share sweep requires one exact1% point per group')
            item=chosen.iloc[0]
            rows.append(dict(recipient_share=float(share),recipient_share_pct=100*float(share),
                ge_lnl_10=item.impact_c0_lin/item.impact_c0_nl,
                ge_y0_lin_10=item.impact_c0_lin,ge_y0_nl_10=item.impact_c0_nl))
            atomic_csv(self.root/'targeting_share_comparison/ge_lnl_by_recipient_share.csv',pd.DataFrame(rows))
        result=pd.DataFrame(rows)
        pe_path=WORK/'results/pe_data/pe_lnl_by_recipient_share.csv'
        if pe_path.exists():
            pe=pd.read_csv(pe_path);pe['recipient_share']=pe.recipient_share.round(9)
            result['recipient_share']=result.recipient_share.round(9)
            both=pd.merge(pe,result,on='recipient_share',validate='one_to_one')
            atomic_csv(self.root/'targeting_share_comparison/targeting_lnl_by_recipient_share.csv',both)
        return result

    def contractions(self,spec,sizes):
        adapter=GEAdapter(self.hh,parameters(spec,self.model))
        frame=self.solve_family(adapter,'ge1_baseline',sizes,'fiscal')
        atomic_csv(self.root/'GE/outputs_ge_other_shocks_final/final_transfer_hank.csv',frame)
        return frame

    def other(self,shock,sizes):
        spec=dict(labor='union',kappa=.01,fiscal_rho=8.,bond='real',monetary='taylor',rigidity='sticky_wages')
        p=parameters(spec,self.model)
        adapter=GEAdapter(self.hh,p)
        key,factor={'monetary':('monetary',-.25),'tfp':('tfp',1.),'beta':('beta',-1.),'tau':('tau',-4.)}[shock]
        frame=self.solve_family(adapter,'hank_'+shock,sizes,key,factor,kind=shock)
        out=self.root/'GE/outputs_ge_other_shocks_final'
        atomic_csv(out/f'final_{shock}_hank.csv',frame)
        atomic_csv(out/f'final_{shock}_hank_pos.csv',frame[frame.size_pct>0])
        return frame


def main():
    p=argparse.ArgumentParser(description="")
    p.add_argument('--root',type=Path,default=DEFAULT_ROOT)
    p.add_argument('--model',type=Path,default=WORK/'results/na800/sd0.005')
    p.add_argument('--plan',type=Path,default=REVIEW/'ge_scenario_plan.json')
    p.add_argument('--horizon',type=int,default=200)
    p.add_argument('--scenarios',nargs='*',default=['ge1_baseline'])
    p.add_argument('--other-shocks',nargs='*',choices=['monetary','tfp','beta','tau'],default=[])
    p.add_argument('--target-shares',nargs='*',type=float,default=[])
    p.add_argument('--recipient-shares',action='store_true')
    p.add_argument('--contractions',action='store_true')
    p.add_argument('--adaptive',action='store_true',help='Actual midpoint solves and refinement, no interpolant smoothing')
    p.add_argument('--sizes',type=float,nargs='*')
    p.add_argument('--tolerance',type=float,default=1e-8)
    p.add_argument('--workers',type=int,default=8)
    p.add_argument('--broyden',action='store_true',help='Safeguarded secant acceleration with fresh exact residuals')
    a=p.parse_args();plan=json.loads(a.plan.read_text());runner=GePaperRunner(a.root,a.model,a.horizon,a.tolerance,a.workers,a.broyden)
    selected={s['id']:s for s in plan['scenarios']}
    for name in a.scenarios:
        spec=selected[name];runner.scenario(spec,a.sizes or CURVE_SIZES,a.adaptive)
    if a.target_shares:runner.targeted(selected['ge1_baseline'],a.target_shares,a.sizes or CURVE_SIZES,a.adaptive)
    if a.recipient_shares:runner.recipient_shares(selected['ge1_baseline'])
    if a.contractions:runner.contractions(selected['ge1_baseline'],a.sizes or [-.035,-.025,-.015,-.01,-.005,-.001,.001,.005,.01,.015,.025,.035])
    for shock in a.other_shocks:
        runner.other(shock,a.sizes or np.linspace(.005,.05,10))


if __name__=='__main__':main()
