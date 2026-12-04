# Transfer announced at t = 0 and paid at t = 1 (Figure 8(b), H.1).
from __future__ import annotations
import os
for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[key]='1'
import argparse,csv,hashlib,json,time
from pathlib import Path
import numpy as np
from scipy.special import ndtr
from household_model import NoiseModel
from transition_paths import HouseholdPath,GEAdapter
from integration_compiled import CompiledIncomeIntegration
from household_jacobian import PAPER_JACOBIAN,paper_household_jacobians

WORK=Path(__file__).resolve().parents[1]
DEFAULT_ROOT=WORK/'results/across_shocks/anticipated_ge'

def digest(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def write_json(path,data):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix(path.suffix+'.tmp')
    tmp.write_text(json.dumps(data,indent=2,allow_nan=False)+'\n',encoding='utf-8')
    tmp.replace(path)

def write_csv(path,rows):
    path=Path(path);tmp=path.with_suffix('.csv.tmp')
    with tmp.open('w',newline='',encoding='utf-8') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    tmp.replace(path)

def main():
    parser=argparse.ArgumentParser(description="")
    parser.add_argument('--root',type=Path,default=DEFAULT_ROOT)
    parser.add_argument('--workers',type=int,default=4)
    sizes=parser.add_mutually_exclusive_group()
    sizes.add_argument('--fractions',type=float,nargs='+',default=[.001,.005,.01,.025,.05,.075,.1])
    sizes.add_argument('--amounts',type=float,nargs='+')
    parser.add_argument('--warm-root',type=Path)
    args=parser.parse_args();root=args.root;root.mkdir(parents=True,exist_ok=True)
    case=WORK/'results/na800/sd0.005';T=200;tol=1e-8
    cache=PAPER_JACOBIAN
    model=NoiseModel.load(case)
    mean_noise=np.exp(model.mu+.5*model.sd**2)*(ndtr(8-model.sd)-ndtr(-8-model.sd))/model.support_mass
    mean_earnings=float(model.pz@model.base@model.q)*mean_noise
    mean_income=mean_earnings+float(model.transfer)
    hashes={str(p.relative_to(WORK)):digest(p) for p in [case/'model.npz',case/'model_metadata.json',cache,cache.with_suffix('.json'),
        Path(__file__),WORK/'code/transition_paths.py',WORK/'code/integration_compiled.py']}
    configuration=dict(experiment='Uniform transfer announced at t=0, paid only at t=1',
        shock_key='fiscal',payment_date=1,announcement_date=0,unit='fraction of baseline mean quarterly total nonasset income',
        mean_earnings=mean_earnings,mean_total_income=mean_income,T=T,tolerance=tol,workers=args.workers,
        sigma=model.sd,n_a=model.na,quadrature_nodes=model.nodes,no_recalibration=True,
        source_hashes=hashes,interpolation='linear',jacobian="central finite-difference household Jacobian, step 1e-6 (PAPER_JACOBIAN)")
    if args.amounts:configuration['actual_transfer_amounts']=sorted(set(args.amounts))
    if args.warm_root:configuration['warm_root']=str(args.warm_root)
    write_json(root/'configuration.json',configuration)
    with HouseholdPath(model,T=T,income_adapter=CompiledIncomeIntegration(),workers=args.workers) as hh:
        ge=GEAdapter(hh,dict(Y_ss=1.,tau=.274,kappa=.01,phi_pi=1.5,rho_fiscal=8.,
            bond_type='real',monetary_policy='taylor',debt_mode='fiscal_rule',
            nominal_rigidity='sticky_wages',wage_setting='union',beta_pc=float(np.mean(model.beta))))
        Jhh=paper_household_jacobians(model)
        shock_unit=np.zeros(T);shock_unit[1]=mean_income
        linear=ge.linear_solution({'fiscal':shock_unit},Jhh);J=linear['jacobian']
        rows=[];known=[]
        for meta_path in args.warm_root.glob('fraction_*/metadata.json') if args.warm_root else ():
            prior=json.loads(meta_path.read_text());prior_cfg=prior.get('configuration',{})
            if not prior.get('success'):continue
            for name in ('T','sigma','n_a','quadrature_nodes','mean_total_income'):
                if prior_cfg.get(name)!=configuration[name]:
                    raise ValueError('Prior initial-guess configuration mismatch: '+name)
            for name in (str(case.relative_to(WORK)/'model.npz'),str(case.relative_to(WORK)/'model_metadata.json')):
                if prior_cfg['source_hashes'].get(name)!=hashes[name]:
                    raise ValueError('Prior initial-guess model hash mismatch')
            with np.load(meta_path.with_name('paths.npz')) as saved:old_U=saved['U'].copy()
            if old_U.shape!=ge.U_ss.shape:raise ValueError('Prior initial-guess path shape mismatch')
            known.append((float(prior['summary']['shock_fraction_mean_income']),old_U))
        known.sort(key=lambda row:row[0])
        if args.amounts:cases=[(float(amount)/mean_income,float(amount)) for amount in sorted(set(args.amounts))]
        else:cases=[(fraction,float(fraction*mean_income)) for fraction in sorted(set(args.fractions))]
        for fraction,amplitude in cases:
            folder=root/('fraction_'+format(fraction,'.12g'))
            folder.mkdir(exist_ok=True);metadata_path=folder/'metadata.json';paths_path=folder/'paths.npz'
            if metadata_path.exists() and paths_path.exists():
                old=json.loads(metadata_path.read_text())
                if old.get('success') and old.get('configuration')==configuration:
                    with np.load(paths_path) as saved:U=saved['U'].copy()
                    known.append((fraction,U));rows.append(old['summary']);print('[resume]',fraction,flush=True);continue
            initial=ge.U_ss+fraction*linear['U_deviation'];guess='linear solution'
            if len(known)>=2:
                lo,Ulo=known[-2];hi,Uhi=known[-1]
                initial=Uhi+(fraction-hi)/(hi-lo)*(Uhi-Ulo);guess='two-point continuation extrapolation'
            elif known:
                lo,Ulo=known[-1];initial=ge.U_ss+(Ulo-ge.U_ss)*fraction/lo;guess='rescaled previous solution'
            shock=np.zeros(T);shock[1]=amplitude
            shocks={'fiscal':shock}
            print('[anticipated GE]',fraction,'delta',amplitude,flush=True);started=time.perf_counter()
            try:solution=ge.solve(shocks,jacobians=J,initial_guess=initial,tol=tol,maxit=80,broyden=False)
            except Exception as exc:
                write_json(folder/'failure.json',dict(error=repr(exc),configuration=configuration,seconds=time.perf_counter()-started))
                raise
            nl=solution['paths'];lin={k:fraction*v for k,v in linear['path_deviations'].items()}
            dy=nl['Y']-ge.Y_ss;dc=nl['C']-ge.C_ss
            row=dict(shock_fraction_mean_income=fraction,shock_pct_mean_income=100*fraction,delta=amplitude,
                linear_output_impact=float(lin['Y'][0]),nonlinear_output_impact=float(dy[0]),
                output_impact_L_over_NL=float(lin['Y'][0]/dy[0]),
                linear_consumption_impact=float(lin['C'][0]),nonlinear_consumption_impact=float(dc[0]),
                consumption_impact_L_over_NL=float(lin['C'][0]/dc[0]),
                maximum_target_residual=float(solution['residual']),
                maximum_goods_market_residual=float(np.max(abs(nl['goods_mkt']))),
                terminal_output_deviation=float(dy[-1]),terminal_consumption_deviation=float(dc[-1]),
                terminal_debt_deviation=float(nl['B'][-1]-ge.B_ss),
                maximum_last20_output_deviation=float(np.max(abs(dy[-20:]))),
                maximum_last20_consumption_deviation=float(np.max(abs(dc[-20:]))),
                maximum_last20_debt_deviation=float(np.max(abs(nl['B'][-20:]-ge.B_ss))),
                iterations=int(solution['iterations']),residual_evaluations=int(solution['residual_evaluations']),
                seconds=time.perf_counter()-started)
            arrays={'U':solution['U'],'shock__fiscal':shocks['fiscal']}
            arrays.update({'nl__'+k:v for k,v in nl.items() if isinstance(v,np.ndarray) and v.shape==(T,)})
            arrays.update({'lin__'+k:v for k,v in lin.items() if isinstance(v,np.ndarray) and v.shape==(T,)})
            np.savez_compressed(paths_path,**arrays)
            write_json(metadata_path,dict(success=True,configuration=configuration,summary=row,parameters=ge.p,
                household_diagnostics=nl.get('diagnostics'),solver_history=solution['history'],
                initial_guess_source=guess,linear_residual=linear['linear_target_residual'],
                nonlinear_method=solution['method'],broyden_updates=solution['broyden_updates'],
                broyden_resets=solution['broyden_resets'],arrays='nonlinear levels; linear deviations'))
            known.append((fraction,solution['U'].copy()));rows.append(row);write_csv(root/'summary.csv',rows)
            print('[done]',json.dumps(row),flush=True)
        if rows:write_csv(root/'summary.csv',rows)
    write_json(root/'completed.json',dict(success=True,observations=len(rows),
        maximum_target_residual=max(r['maximum_target_residual'] for r in rows),
        sources_unchanged=all(digest(WORK/p)==v for p,v in hashes.items())))

if __name__=='__main__':main()
