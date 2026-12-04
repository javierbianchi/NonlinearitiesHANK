# Solves the appendix model cases (10,000-point grid, 640/960-point grids, low-noise grids).
from __future__ import annotations
import os,tempfile
from pathlib import Path
for name in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ.setdefault(name,'1')
os.environ['PYTHONDONTWRITEBYTECODE']='1'
os.environ.setdefault('NUMBA_CACHE_DIR',str(Path(tempfile.gettempdir())/'small_is_small_numba_cache'))
import argparse,csv,hashlib,json,math,time,uuid,shutil,ctypes,sys,subprocess
from types import MethodType
from functools import partial
import numpy as np
from household_model import NoiseModel
from model_setup import double_exponential_grid,GRID_RULE
from knot_derivatives import knot_derivatives
import policy_newton as acceleration
import variant_backend as backend
from saved_model_impact import CompiledSavedImpactEvaluator
ROOT=Path(__file__).resolve().parents[1]
BASE=ROOT/'results/na800/sd0.005'
ANALYSIS=ROOT/'analysis/grid_derivatives_sd0p001'
NAMES=('a','beta','beta_weights','P','pz','eps','q','base')
MAIN_CASES=['sd0.001','sd0.0025','sd0.005','sd0.01','sd0.05','sd0.1','na400','na1600','na3200','na9000','na10000']
LOW_CASES=[f'low001_na{n}' for n in [400,800,1600,3200,9000,10000]]
CASES=MAIN_CASES+LOW_CASES
RUN_CONTEXT=dict(run_id=uuid.uuid4().hex,pid=os.getpid(),requested_cases=[],build_scope='appendix_case_preparation',reuse_only=None)
class VariantModel(NoiseModel):
    egm_map=backend.fast_egm_map
    solve_distribution=backend.warm_solve_distribution

def sha_file(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def sha_array(a):return hashlib.sha256(np.ascontiguousarray(a,dtype=np.float64).tobytes()).hexdigest()
def atomic_text(p,text):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);tmp=p.with_name('.'+p.name+'.'+uuid.uuid4().hex+'.tmp');tmp.write_text(text,encoding='utf-8')
    for attempt in range(200):
        try:tmp.replace(p);return
        except PermissionError:
            if attempt==199:raise
            time.sleep(.1)
def atomic_json(p,data):atomic_text(p,json.dumps(data,indent=2,allow_nan=False))
def log(stage,**extra):
    data=dict({'stage':stage,'utc':time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),**RUN_CONTEXT,**extra})
    progress_root=ROOT/'output/appendix_tables'
    atomic_json(progress_root/'case_runs'/f"{RUN_CONTEXT['pid']}_{RUN_CONTEXT['run_id']}.json",data)
    atomic_json(progress_root/'cases_progress.json',data);print(json.dumps(data),flush=True)
def spec(label):
    if label.startswith('low001_na'):return int(label.split('_na')[1]),.001
    return (800,float(label[2:])) if label.startswith('sd') else (int(label[2:]),.005)
def case_paths(label):
    n,sd=spec(label)
    if label.startswith('low001_na'):
        return (case_paths('sd0.001')[0] if n==800 else ANALYSIS/f'na{n}'),ANALYSIS/f'na{n}/derivatives.json'
    primary=ROOT/'results/na800'/f'sd{sd:g}'
    model=primary if label.startswith('sd') and label!='sd0.1' and (primary/'model.npz').exists() else ROOT/'output/kv_variants'/label
    return model,ROOT/'output/knot_table_kv'/label/'derivatives.json'
def validate_model(case,n,sd,base):
    case=Path(case).resolve()
    if not case.is_relative_to(ROOT.resolve()):raise ValueError('External model fallback is forbidden')
    m=NoiseModel.load(case)
    if m.na!=n or m.sd!=sd:raise ValueError(f'{case}: wrong n_a or sigma')
    np.testing.assert_array_equal(m.a,double_exponential_grid(0.,4000.,n))
    for key in NAMES[1:]:np.testing.assert_array_equal(getattr(m,key),getattr(base,key))
    for key in ('r','transfer','annual_gdp'):
        if getattr(m,key)!=getattr(base,key):raise ValueError(f'{case}: mismatched {key}')
    if not np.isfinite(m.D).all() or np.min(m.D)<0 or abs(m.D.sum()-1)>1e-10:raise ValueError(f'{case}: invalid stationary mass')
    np.testing.assert_allclose(m.D.sum(axis=(1,2)),base.beta_weights,rtol=0,atol=1e-12)
    for section,key,bound in [('policy','residual',1e-11),('quadrature','maximum_map_residual',5e-10),('distribution','residual',1e-14)]:
        value=m.diagnostics.get(section,{}).get(key,float('nan'))
        if not np.isfinite(value) or value>bound:raise ValueError(f'{case}: stored {section} check does not meet {bound:g}')
    return m

def project_mass(source,target_grid):
    j=np.clip(np.searchsorted(target_grid,source.a,side='right')-1,0,len(target_grid)-2)
    fraction=np.clip((source.a-target_grid[j])/(target_grid[j+1]-target_grid[j]),0,1)
    out=np.zeros((source.nb,source.nz,len(target_grid)))
    for b in range(source.nb):
        for z in range(source.nz):out[b,z]=np.bincount(j,weights=source.D[b,z]*(1-fraction),minlength=len(target_grid))+np.bincount(j+1,weights=source.D[b,z]*fraction,minlength=len(target_grid))
    np.testing.assert_allclose(out.sum(axis=-1),source.D.sum(axis=-1),rtol=0,atol=1e-13)
    return out

def find_warm(n,sd,base):
    parents=[ROOT/'results/na800',ROOT/'output/kv_variants',ROOT/'analysis/grid_derivatives_sd0p001']
    ranked=[]
    for parent in parents:
        for p in parent.glob('*/model_metadata.json'):
            if not (p.parent/'model.npz').exists():continue
            meta=json.loads(p.read_text());score=abs(math.log(meta['na']/n))+2*abs(math.log(meta['sigma']/sd))
            ranked.append((score,-meta['na'],p.parent,meta))
    for _,_,p,meta in sorted(ranked,key=lambda x:(x[0],x[1],str(x[2]))):
        try:return validate_model(p,meta['na'],meta['sigma'],base),p
        except (ValueError,AssertionError):continue
    return base,BASE

def publish_files(src,dest):
    if not any(dest.resolve().is_relative_to(folder.resolve()) for folder in [ROOT/'output',ANALYSIS]):raise ValueError('Publish target outside owned output roots')
    dest.mkdir(parents=True,exist_ok=True)
    for file in src.iterdir():
        target=dest/file.name;tmp=dest/('.'+file.name+'.'+uuid.uuid4().hex+'.tmp');shutil.copy2(file,tmp)
        for attempt in range(200):
            try:tmp.replace(target);break
            except PermissionError:
                if attempt==199:raise
                time.sleep(.1)
        if sha_file(file)!=sha_file(target):raise RuntimeError(f'Publication checksum failed: {target}')

def build_model(label,n,sd,base,work,workers):
    a=double_exponential_grid(0.,4000.,n);warm,warm_case=find_warm(n,sd,base)
    inputs={key:getattr(base,key) for key in NAMES};inputs['a']=a
    inputs.update(r=base.r,transfer=base.transfer,annual_gdp=base.annual_gdp,calibration=base.calibration+f' | frozen-baseline plain-grid variant na={n}, sigma={sd:g}')
    fingerprint=hashlib.sha256()
    for key in NAMES:fingerprint.update(key.encode());fingerprint.update(np.ascontiguousarray(inputs[key],dtype=np.float64).tobytes())
    fingerprint.update(f'sd={sd:.17g};r={base.r:.17g};T={base.transfer:.17g};Y={base.annual_gdp:.17g};grid=double_exponential'.encode());inputs['fingerprint']=fingerprint.hexdigest()
    m=VariantModel(inputs,sd,nodes=base.nodes);m.state_workers=workers
    candidates={}
    for name,source in [('baseline',base),('nearest',warm)]:candidates[name]=np.array([[np.interp(a,source.a,source.c_pts[b,z]) for z in range(base.nz)] for b in range(base.nb)])
    scores={name:float(np.max(np.abs(m.egm_map(c)-c))) for name,c in candidates.items()};chosen=min(scores,key=scores.get)
    initial_parity=None
    if sd!=.005:
        fast=m.egm_map(candidates[chosen]);gold=backend.ORIGINAL_EGM(m,candidates[chosen]);gap=float(np.max(np.abs(fast-gold)));relative=float(np.max(np.abs(fast-gold)/np.maximum(abs(gold),1e-300)))
        if gap>=1e-11 or relative>=1e-12:raise RuntimeError('Compiled/original initial-map parity failed')
        initial_parity=dict(maximum_absolute_gap=gap,maximum_relative_gap=relative)
    m._save_iteration=lambda c,mapped,i,residual,nodes:backend.save_iteration(work,c,mapped,i,residual,nodes)
    acceleration.policy_jacobian_matrices=partial(backend.chunked_policy_jacobian_matrices,chunk_size=512)
    log('policy_solve',case=label,n_a=n,sd=sd,warm_case=str(warm_case),warm_residuals=scores)
    for attempt in range(5):
        acceleration.solve_policy_newton(m,warm=candidates[chosen] if attempt==0 else m.c_pts,tol=1e-11,rebuild_every=6,verbose=True)
        original=backend.ORIGINAL_EGM(m,m.c_pts);error=float(np.max(abs(original-m.c_pts)))
        if error>1e-11:raise RuntimeError(f'Original policy residual {error}')
        m.diagnostics['original_map_validation']=dict(residual=error,tolerance=1e-11)
        m.egm_map=MethodType(backend.ORIGINAL_EGM,m)
        try:check=m.verify_quadrature()
        finally:del m.egm_map
        if check['maximum_map_residual']<=5e-10:break
        m.nodes*=2
        if m.nodes>128:raise RuntimeError('Quadrature requires >128 nodes')
    else:raise RuntimeError('Quadrature refinement did not converge')
    m._distribution_warm_start=project_mass(warm,a)
    log('stationary_distribution',case=label,policy_residual=m.diagnostics['policy']['residual'],quadrature=check)
    m.solve_distribution(method='forward',tolerance=1e-14)
    if not np.isfinite(m.D).all() or np.min(m.D)<0 or abs(m.D.sum()-1)>1e-10:raise RuntimeError('Invalid distribution')
    np.testing.assert_allclose(m.D.sum(axis=(1,2)),base.beta_weights,rtol=0,atol=1e-12)
    model_dir=work/'model';m.save(model_dir)
    meta_path=model_dir/'model_metadata.json';meta=json.loads(meta_path.read_text());meta.update(grid_rule=GRID_RULE,grid_sha256=sha_array(m.a),input_array_sha256={k:sha_array(getattr(m,k)) for k in NAMES},baseline_case=str(BASE),baseline_input_fingerprint=base.input_fingerprint,warm_start_case=str(warm_case),warm_start_strategy=chosen,initial_compiled_map_parity=initial_parity,solver_configuration=dict(state_workers=workers,jacobian_chunk_rows=512,rebuild_every=6),integration_backend='existing compiled expectation; original row-chunked Jacobian; original final policy/quadrature checks; original Young stationary transitions with warm initialization')
    atomic_json(meta_path,meta)
    target,_=case_paths(label)
    if (target/'model.npz').exists():raise FileExistsError(f'Target appeared during solve: {target}')
    publish_files(model_dir,target)
    return validate_model(target,n,sd,base),target

def normalize_low_noise_cache(label,case,m,d,target):
    if not label.startswith('low001_na') or 'knot' in d:return d
    if d.get('na')!=m.na or d.get('sigma')!=m.sd or d.get('grid_rule')!=GRID_RULE:raise RuntimeError(f'{target}: incompatible analysis cache')
    np.testing.assert_array_equal(d.get('fixed_beta'),m.beta)
    for key in ('r','transfer','annual_gdp'):
        if d.get(key)!=getattr(m,key):raise RuntimeError(f'{target}: analysis {key} mismatch')
    if d.get('grid_sha256')!=sha_array(m.a):raise RuntimeError(f'{target}: analysis grid hash mismatch')
    for section,key in [('policy','residual'),('quadrature','maximum_map_residual'),('distribution','residual')]:
        if d.get('diagnostics',{}).get(section,{}).get(key)!=m.diagnostics[section][key]:raise RuntimeError(f'{target}: analysis/model diagnostics mismatch')
    C={f'C{j}':float(d['C'][str(j)]) for j in range(1,5)}
    if not all(np.isfinite(value) for value in C.values()):raise RuntimeError(f'{target}: nonfinite analysis derivative')
    for j in range(1,5):
        expected=25*.04**j*C[f'C{j}']/math.factorial(j)
        if not np.isclose(d['b'][str(j)],expected,rtol=1e-12,atol=1e-12):raise RuntimeError(f'{target}: analysis normalization mismatch')
    errors=[float(x.get('relative_error',float('inf'))) for x in d.get('C4_finite_difference_check',[])]
    if not errors or not np.isfinite(errors).all() or min(errors)>=1e-4:raise RuntimeError(f'{target}: analysis C4 finite-difference check failed')
    digest=sha_file(case/'model.npz');hashes={k:sha_array(getattr(m,k)) for k in NAMES}
    d.update(case=str(case.resolve()),source_case=str(case.resolve()),model_sha256=digest,source_model_sha256=digest,sd=m.sd,n_a=m.na,input_array_sha256=hashes,beta_sha256=hashes['beta'],computed_orders=[1,2,3,4],knot=C,knot_borrowing_kink_part={f'C{k}':v for k,v in d.get('borrowing',{}).items()},original_analysis_derivative_sha256=sha_file(target),provenance_metadata_normalized_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()))
    atomic_json(target,d)
    return d


def add_low_noise_compatibility(label,m,d,target):
    if not label.startswith('low001_na'):return d
    compatible=dict(d,na=m.na,sigma=m.sd,C={str(j):d['knot'][f'C{j}'] for j in range(1,5)},b={str(j):25*.04**j*d['knot'][f'C{j}']/math.factorial(j) for j in range(1,5)},grid_points_below_0p5=int(np.sum(m.a<.5)),fixed_beta=m.beta.tolist())
    compatible.setdefault('origin','solved by code/prepare_appendix_cases.py')
    if compatible!=d:atomic_json(target,compatible)
    return compatible


def ensure_derivatives(label,case,m,base,work):
    _,target=case_paths(label);digest=sha_file(case/'model.npz')
    if target.exists():
        d=normalize_low_noise_cache(label,case,m,json.loads(target.read_text()),target)
        if d.get('model_sha256',d.get('source_model_sha256'))==digest and d.get('sd')==m.sd and d.get('n_a')==m.na and d.get('annual_gdp')==m.annual_gdp and all(f'C{j}' in d.get('knot',{}) and np.isfinite(d['knot'][f'C{j}']) for j in range(1,5)):
            if d.get('computed_orders')!=[1,2,3,4]:raise RuntimeError(f'{target}: cache must explicitly contain computed orders1-4')
            fd=d.get('C4_finite_difference_check',[])
            errors=[float(x.get('relative_error',float('inf'))) for x in fd]
            if not errors or not np.isfinite(errors).all() or min(errors)>=1e-4:raise RuntimeError(f'{target}: missing or failed C4 check')
            expected_hashes={k:sha_array(getattr(m,k)) for k in NAMES}
            if any(d.get('input_array_sha256',{}).get(k)!=v for k,v in expected_hashes.items()):raise RuntimeError(f'{target}: saved input hashes differ from model')
            if d.get('grid_rule')!=GRID_RULE or d.get('grid_sha256')!=expected_hashes['a']:raise RuntimeError(f'{target}: grid provenance mismatch')
            if Path(d['case']).resolve()!=case.resolve():d.update(case=str(case.resolve()),source_case=str(case.resolve()));atomic_json(target,d)
            return add_low_noise_compatibility(label,m,d,target)
        raise RuntimeError(f'Stale derivative cache must not be reused: {target}')
    log('knot_derivatives',case=label,n_a=m.na,sd=m.sd)
    C,borrowing,by_atom=knot_derivatives(m,nmax=4);first=m.derivatives();C[1]=first['C1']
    if not all(np.isfinite(v) for v in C.values()):raise RuntimeError('Nonfinite derivative')
    for j in range(2,5):np.testing.assert_allclose(by_atom[j].sum(),C[j],rtol=2e-12,atol=2e-9)
    fd=[]
    for h in [1e-6,3e-7,1e-7]:
        print(f'[C4 finite difference] {label}: step={h:g}',flush=True)
        plus,_,_=knot_derivatives(m,delta=h,nmax=3);minus,_,_=knot_derivatives(m,delta=-h,nmax=3);value=(plus[3]-minus[3])/(2*h);fd.append(dict(step_model=h,C4_centered=value,relative_error=abs(value-C[4])/max(abs(C[4]),1.)))
    if not all(np.isfinite(x['relative_error']) and np.isfinite(x['C4_centered']) for x in fd) or min(x['relative_error'] for x in fd)>=1e-4:raise RuntimeError(f'C4 finite-difference validation failed: {fd}')
    hashes={k:sha_array(getattr(m,k)) for k in NAMES}
    d=dict(case=str(case.resolve()),source_case=str(case.resolve()),model_sha256=digest,source_model_sha256=digest,sd=m.sd,n_a=m.na,annual_gdp=m.annual_gdp,r=m.r,transfer=m.transfer,grid_rule=GRID_RULE,grid_sha256=hashes['a'],beta_sha256=hashes['beta'],input_array_sha256=hashes,baseline_input_fingerprint=base.input_fingerprint,input_fingerprint=m.input_fingerprint,computed_orders=[1,2,3,4],knot={f'C{j}':float(v) for j,v in C.items()},knot_borrowing_kink_part={f'C{j}':float(v) for j,v in borrowing.items()},C4_finite_difference_check=fd,constrained_share=float(first['lambda']),diagnostics=m.diagnostics,computed_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()))
    deriv_dir=work/'derivatives';deriv_dir.mkdir();atomic_json(deriv_dir/'derivatives.json',d);np.savez_compressed(deriv_dir/'knot_by_atom.npz',by_atom=by_atom);publish_files(deriv_dir,target.parent)
    return add_low_noise_compatibility(label,m,d,target)

def ensure_figure_curve(label,case,d,workers):
    if label not in ('na400','na3200'):return
    desired=np.linspace(0.,1.,61) if label=='na400' else np.r_[np.linspace(0.,1.,61),np.linspace(1.,10.,61)[1:]]
    target=case/'impact_responses.csv';provenance=case/'impact_responses_provenance.json';existing={};prior={}
    if target.exists():
        if not provenance.exists():raise RuntimeError(f'Unverified response curve must not be reused: {target}')
        prior=json.loads(provenance.read_text())
        if prior.get('model_sha256')!=d['model_sha256']:raise RuntimeError(f'Stale response curve must not be reused: {target}')
        if prior.get('response_csv_sha256') and prior['response_csv_sha256']!=sha_file(target):raise RuntimeError(f'Saved response CSV checksum mismatch: {target}')
        with target.open(newline='') as stream:
            for row in csv.DictReader(stream):
                if not all(np.isfinite(float(value)) for value in row.values()):raise RuntimeError(f'Nonfinite saved response: {target}')
                existing[round(float(row['shock_pct']),12)]=row
    C={j:float(d['knot'][f'C{j}']) for j in range(1,5)};gdp=d['annual_gdp']
    def polynomial_columns(pct):
        h=gdp*float(pct)/100.
        return {name:100/gdp*sum(C[j]*h**j/math.factorial(j) for j in range(1,order+1)) for order,name in enumerate(['linear','second_order','third_order','fourth_order'],1)}
    changed=False
    for row in existing.values():
        expected=polynomial_columns(float(row['shock_pct']))
        for name,value in expected.items():
            if not np.isclose(float(row[name]),value,rtol=1e-12,atol=2e-14):changed=True
            row[name]=value
    missing=[x for x in desired if round(float(x),12) not in existing]
    deriv_hash=sha_file(case_paths(label)[1]);knot_hash=hashlib.sha256(json.dumps(d['knot'],sort_keys=True,separators=(',',':')).encode()).hexdigest()
    if not missing and not changed:
        prior.update(derivatives_sha256=deriv_hash,knot_sha256=knot_hash,response_csv_sha256=sha_file(target))
        atomic_json(provenance,prior)
        return
    if not case.resolve().is_relative_to((ROOT/'output/kv_variants').resolve()):raise ValueError('Refusing to alter primary saved-response data')
    audits=prior.get('nonlinear_level_backend_audit',[])
    if missing:
        with CompiledSavedImpactEvaluator(case,workers=workers) as evaluator:
            audits=[]
            for delta in [0.,.01,.04,.4]:
                print(f'[saved impact audit] {label}: delta={delta:g}',flush=True)
                value=evaluator(delta);reference=evaluator.model.impact(delta);gap=abs(value-reference)
                if gap>=1e-12:raise RuntimeError('Compiled impact-level parity failed')
                audits.append(dict(delta_model=delta,absolute_gap=gap))
            zero=evaluator(0.)
            for number,pct in enumerate(missing,1):
                if number==1 or number%10==0:print(f'[saved impact curve] {label}: {number}/{len(missing)}, shock={pct:g}%',flush=True)
                h=gdp*float(pct)/100.;level=evaluator(h)
                existing[round(float(pct),12)]=dict(shock_pct=float(pct),nonlinear=100/gdp*(level-zero),**polynomial_columns(pct),delta_model=h,consumption_model=level)
    import io
    output=io.StringIO(newline='');columns=['shock_pct','nonlinear','linear','second_order','third_order','fourth_order','delta_model','consumption_model'];writer=csv.DictWriter(output,fieldnames=columns);writer.writeheader();writer.writerows([{k:existing[key][k] for k in columns} for key in sorted(existing)])
    atomic_text(target,output.getvalue());atomic_json(provenance,dict(model_sha256=d['model_sha256'],derivatives_sha256=deriv_hash,knot_sha256=knot_hash,response_csv_sha256=sha_file(target),case=str(case),range=[0.,max(float(row['shock_pct']) for row in existing.values())],points=len(existing),narrow_only=bool(max(float(row['shock_pct']) for row in existing.values())<=1.),shock_pct_units='percentage points of annual GDP',response_units='percentage points of annual GDP',computed_orders=[1,2,3,4],nonlinear_level_backend_audit=audits))
    log('figure_curve_ready',case=label,response_csv=str(target),points=len(existing),maximum_shock_pct=float(max(desired)))

def refresh_low_noise_csv(base):
    rows=[];evidence=[]
    for label in LOW_CASES:
        n,sd=spec(label);case,target=case_paths(label)
        if not (case/'model.npz').exists() or not target.exists():
            log('low_noise_csv_pending',missing_case=label)
            return False
        m=validate_model(case,n,sd,base);d=ensure_derivatives(label,case,m,base,ANALYSIS/'unused_for_cache_validation');raw=d.get('knot',d.get('C'));C={j:float(raw.get(f'C{j}',raw.get(str(j)))) for j in range(1,5)}
        digest=sha_file(case/'model.npz')
        if d.get('model_sha256')!=digest:raise RuntimeError(f'{target}: low-noise model binding missing')
        row=dict(na=n,sigma=sd,grid_points_below_0p5=int(np.sum(m.a<.5)),**{f'b{j}':25*.04**j*C[j]/math.factorial(j) for j in range(1,5)},**{f'C{j}':C[j] for j in range(1,5)},policy_residual=m.diagnostics['policy']['residual'],quadrature_residual=m.diagnostics['quadrature']['maximum_map_residual'],stationary_residual=m.diagnostics['distribution']['residual'],total_mass=float(m.D.sum()),C4_fd_relative_error=min(x['relative_error'] for x in d['C4_finite_difference_check']),model_case=case.relative_to(ROOT).as_posix(),derivatives_file=target.relative_to(ROOT).as_posix(),source_model_sha256=digest,derivatives_sha256=sha_file(target),grid_sha256=sha_array(m.a))
        rows.append(row);evidence.append(dict(case=label,**{k:row[k] for k in ['model_case','derivatives_file','source_model_sha256','derivatives_sha256','grid_sha256']}))
    import io
    stream=io.StringIO(newline='');writer=csv.DictWriter(stream,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    atomic_text(ANALYSIS/'grid_derivatives_sd0p001.csv',stream.getvalue());atomic_json(ANALYSIS/'rebuild_manifest.json',dict(complete=True,sigma=.001,computed_orders=[1,2,3,4],coefficient_formula='b_n=25*(0.04**n)*C_n/factorial(n)',cases=evidence,updated_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime())))
    log('low_noise_csv_ready',rows=len(rows),path=str(ANALYSIS/'grid_derivatives_sd0p001.csv'))
    return True


def wait_for_job(pid,status_path):
    if not pid:return
    if os.name!='nt':raise ValueError('--wait-pid currently requires Windows')
    k=ctypes.WinDLL('kernel32',use_last_error=True);k.OpenProcess.argtypes=[ctypes.c_ulong,ctypes.c_int,ctypes.c_ulong];k.OpenProcess.restype=ctypes.c_void_p;k.WaitForSingleObject.argtypes=[ctypes.c_void_p,ctypes.c_ulong];k.CloseHandle.argtypes=[ctypes.c_void_p]
    handle=k.OpenProcess(0x100000|0x1000,False,pid)
    if handle:
        try:
            while k.WaitForSingleObject(handle,30000)==258:pass
        finally:k.CloseHandle(handle)
    if status_path and json.loads(Path(status_path).read_text()).get('stage')!='complete':raise RuntimeError('Preceding producer did not complete')

def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--cases',nargs='+',choices=CASES,default=CASES);parser.add_argument('--workers',type=int,default=2);parser.add_argument('--reuse-only',action='store_true',help='Validate/reindex saved cases; fail instead of solving or differentiating missing cases');parser.add_argument('--wait-pid',type=int);parser.add_argument('--wait-status',type=Path);args=parser.parse_args()
    RUN_CONTEXT.update(requested_cases=list(args.cases),reuse_only=bool(args.reuse_only),workers=args.workers,started_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()))
    wait_for_job(args.wait_pid,args.wait_status)
    base=NoiseModel.load(BASE)
    if base.na!=800 or base.sd!=.005 or GRID_RULE!='double_exponential':raise RuntimeError('Calibrated baseline is required')
    np.testing.assert_array_equal(base.a,double_exponential_grid(0.,4000.,800))
    scratch=Path(tempfile.mkdtemp(prefix='small_is_small_cases_'));log('start',cases=args.cases,scratch=str(scratch),workers=args.workers)
    for label in args.cases:
        n,sd=spec(label);work=scratch/label;work.mkdir();case,_=case_paths(label)
        if (case/'model.npz').exists():m=validate_model(case,n,sd,base)
        elif args.reuse_only:raise FileNotFoundError(f'Reuse-only mode: missing saved model {case}')
        else:m,case=build_model(label,n,sd,base,work,args.workers)
        if args.reuse_only and not case_paths(label)[1].exists():raise FileNotFoundError(f'Reuse-only mode: missing derivative cache for {label}')
        d=ensure_derivatives(label,case,m,base,work);ensure_figure_curve(label,case,d,args.workers)
        subprocess.run([sys.executable,str(ROOT/'code/update_derivative_index.py')],check=True)
        log('case_ready',case=label,model_case=str(case),model_sha256=d['model_sha256'],derivatives_file=str(case_paths(label)[1]))
    if any(label in LOW_CASES for label in args.cases):
        if not refresh_low_noise_csv(base) and all(label in args.cases for label in LOW_CASES):raise RuntimeError('Full low-noise CSV is incomplete')
    log('complete',cases=args.cases)
if __name__=='__main__':
    k=None
    if os.name=='nt':
        k=ctypes.WinDLL('kernel32',use_last_error=True);k.SetThreadExecutionState.argtypes=[ctypes.c_ulong];k.SetThreadExecutionState.restype=ctypes.c_ulong
        if not k.SetThreadExecutionState(0x80000001):raise ctypes.WinError(ctypes.get_last_error())
    try:main()
    finally:
        if k:k.SetThreadExecutionState(0x80000000)
