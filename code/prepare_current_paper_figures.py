# Figure inputs for Figure 4 and the grid comparisons.
from __future__ import annotations
import argparse,csv,hashlib,json,math
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'output/current_paper_figures'
CASES=[('sd0.005',ROOT/'results/na800/sd0.005',800,.005),('sd0.01',ROOT/'results/na800/sd0.01',800,.01),('na400',ROOT/'output/kv_variants/na400',400,.005),('na3200',ROOT/'output/kv_variants/na3200',3200,.005)]

def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def inside_root(path):
    if not Path(path).resolve().is_relative_to(ROOT.resolve()):raise ValueError(f'Input outside this run: {path}')
def atomic_json(path,data):
    path.parent.mkdir(parents=True,exist_ok=True);tmp=path.with_suffix(path.suffix+'.tmp');tmp.write_text(json.dumps(data,indent=2,allow_nan=False),encoding='utf-8');tmp.replace(path)
def near(a,b):return abs(float(a)-float(b))<=1e-12*max(1,abs(float(b)))

def baseline_fourth_source(model,gdp):
    from prepare_mixed_grid_orders import read_model,validate_fine,signature
    fine=ROOT/'output/kv_variants/na10000'
    derivative=ROOT/'output/knot_table_kv/na10000/derivatives.json'
    for p in [fine/'model.npz',fine/'model_metadata.json',derivative]:
        inside_root(p)
        if not p.is_file():raise FileNotFoundError(f'Missing baseline fourth-order input: {p.relative_to(ROOT)}')
    cache=json.loads(derivative.read_text(encoding='utf-8-sig'))
    if Path(cache.get('case',cache.get('source_case',''))).resolve()!=fine.resolve():raise ValueError('Fine fourth-order derivative cache belongs to another case')
    if cache.get('model_sha256',cache.get('source_model_sha256'))!=sha(fine/'model.npz'):raise ValueError('Fine fourth-order model SHA256 mismatch')
    if cache.get('computed_orders')!=[1,2,3,4]:raise ValueError('Fine fourth-order cache must contain exactly orders1-4')
    fd=cache.get('C4_finite_difference_check',[])
    if not fd or min(x.get('relative_error',math.inf) for x in fd)>=1e-4:raise ValueError('Fine fourth-order cache lacks a passed C4 check')
    base_arrays,base_meta=read_model(model);fine_arrays,fine_meta=read_model(fine)
    differences=validate_fine(base_arrays,base_meta,fine_arrays,fine_meta,cache)
    if cache.get('grid_rule')!='double_exponential' or not near(cache['annual_gdp'],gdp):raise ValueError('Wrong fine fourth-order grid or GDP units')
    for name,array in fine_arrays.items():
        digest=hashlib.sha256(np.ascontiguousarray(array,dtype=np.float64).tobytes()).hexdigest()
        if cache.get('input_array_sha256',{}).get(name)!=digest:raise ValueError(f'Fine fourth-order input hash mismatch: {name}')
    coef=[float(cache['knot'][f'C{k}']) for k in range(1,5)]
    if not all(math.isfinite(x) for x in coef):raise ValueError('Nonfinite fine fourth-order coefficients')
    return coef,dict(case_label='na10000',source_case=str(fine.resolve()),model_sha256=sha(fine/'model.npz'),
        model_metadata_source=str(fine/'model_metadata.json'),model_metadata_sha256=sha(fine/'model_metadata.json'),
        coefficient_source=str(derivative),coefficient_sha256=sha(derivative),n_a=10000,sigma=.005,
        annual_gdp=gdp,computed_orders=[1,2,3,4],coefficients=coef,all_polynomial_terms_from_same_case=True,
        economic_inputs_sha256=signature(fine_arrays,fine_meta),maximum_economic_input_differences=differences)

def prepare_case(label,model,na,sigma):
    derivative=ROOT/f'output/knot_table_kv/{label}/derivatives.json';response=model/'impact_responses.csv';meta_file=model/('model_metadata.json' if label in {'na400','na3200'} else 'metadata.json');npz=model/'model.npz'
    for f in [derivative,response,meta_file,npz]:
        inside_root(f)
        if not f.is_file():raise FileNotFoundError(f'Missing current-run input: {f.relative_to(ROOT)}')
    cache=json.loads(derivative.read_text());meta=json.loads(meta_file.read_text());case_path=Path(cache.get('case',cache.get('source_case',''))).resolve()
    if case_path!=model.resolve():raise ValueError('Derivative cache belongs to a different case')
    if cache.get('model_sha256',cache.get('source_model_sha256'))!=sha(npz):raise ValueError('Derivative/model SHA256 mismatch')
    if int(cache.get('n_a',-1))!=na or int(meta.get('na',meta.get('n_a',-1)))!=na:raise ValueError('Wrong asset-grid size')
    model_sigma=meta.get('sigma',meta.get('sd_xi',meta.get('sd',meta.get('sigma_N'))))
    if model_sigma is None or not near(model_sigma,sigma) or not near(cache.get('sd',-1),sigma):raise ValueError('Wrong noise-shock standard deviation')
    if not set(range(1,5)).issubset(cache.get('computed_orders',[])):raise ValueError('Cache has not computed all orders 1-4')
    knot=cache.get('knot',{});coef=[float(knot[f'C{k}']) for k in range(1,5)];gdp=float(cache['annual_gdp'])
    if not all(math.isfinite(v) for v in coef) or not (gdp>0 and math.isfinite(gdp)):raise ValueError('Invalid coefficients or GDP scale')
    with response.open(newline='',encoding='utf-8') as f:rows=list(csv.DictReader(f))
    points=sorted((float(r['shock_pct']),float(r['nonlinear']),r) for r in rows if -1e-12<=float(r['shock_pct'])<=1+1e-12)
    xs=np.asarray([r[0] for r in points]);ys=np.asarray([r[1] for r in points])
    if len(xs)<3 or not np.isfinite(xs).all() or not np.isfinite(ys).all() or not near(xs[0],0) or not near(xs[-1],1):raise ValueError('Nonlinear responses must cover 0%-1% without extrapolation')
    if not np.all(np.diff(xs)>0):raise ValueError('Duplicate or unsorted nonlinear sample points')
    fourth_coef=coef;fourth_source=None
    if label=='sd0.005':fourth_coef,fourth_source=baseline_fourth_source(model,gdp)
    grid=np.linspace(0,1,401);delta=gdp*grid/100
    series={'nonlinear':{'x':xs.tolist(),'y':ys.tolist()}}
    check={}
    for order,name in enumerate(['linear','second','third','fourth'],1):
        line_coef=fourth_coef if order==4 else coef
        y=100/gdp*sum(line_coef[k-1]*delta**k/math.factorial(k) for k in range(1,order+1));series[name]={'x':grid.tolist(),'y':y.tolist()}
        field={1:'linear',2:'second_order_knot',3:'third_order_knot',4:'fourth_order_knot'}[order]
        if (order<4 or fourth_source is None) and all(field in p[2] and p[2][field]!='' for p in points):
            expected=100/gdp*sum(coef[k-1]*(gdp*xs/100)**k/math.factorial(k) for k in range(1,order+1));saved=np.asarray([float(p[2][field]) for p in points]);err=float(np.max(np.abs(expected-saved)));check[field]=err
            if err>1e-8*max(1,float(np.max(np.abs(expected)))):raise ValueError(f'Cached {field} disagrees with the same-case knot coefficients')
    output=OUT/f'curves/{label}/curves_narrow1.json'
    provenance={'case_label':label,'source_case':str(model.resolve()),'model_sha256':sha(npz),'model_metadata_source':str(meta_file),'model_metadata_sha256':sha(meta_file),'coefficient_source':str(derivative),'coefficient_sha256':sha(derivative),'nonlinear_source':str(response),'nonlinear_sha256':sha(response),'n_a':na,'sigma':sigma,'annual_gdp':gdp,'derivative_method':'knot','computed_orders':[1,2,3,4],'all_polynomial_terms_from_same_case':True,'x_units':'percent annual GDP','y_units':'percent annual GDP','cached_lower_order_errors':check}
    provenance.update(series_grid_sizes={name:(10000 if name=='fourth' and fourth_source else na) for name in series},
        polynomial_coefficients={name:(fourth_coef[:] if order==4 else coef[:order]) for order,name in enumerate(['linear','second','third','fourth'],1)},
        fourth_order_grid_override=fourth_source is not None,
        polynomial_source_rule='Every polynomial uses all coefficients from its own model; baseline fourth only uses matched10000.')
    if fourth_source is not None:provenance['fourth_order_source']=fourth_source
    atomic_json(output,{'panel':'narrow1','case':label,'method':'knot','meta':provenance,'series':series});return {'case':label,'status':'ready','curves':str(output.relative_to(ROOT)),**provenance}

def prepare_grid():
    source=ROOT/'results_numerical_robustness/figdata/grid_pe.csv';inside_root(source)
    with source.open(newline='',encoding='utf-8') as f:reader=csv.DictReader(f);rows=list(reader);fields=reader.fieldnames
    needed=['x','r640','r800','r960']
    if any(k not in fields for k in needed):raise ValueError('Current grid panel requires exactly saved 640/800/960 series')
    if not rows or any(not math.isfinite(float(r[k])) for r in rows for k in needed):raise ValueError('Invalid current grid-panel samples')
    dest=OUT/'grid_pe.csv';dest.parent.mkdir(parents=True,exist_ok=True)
    with dest.open('w',newline='',encoding='utf-8') as f:writer=csv.DictWriter(f,fieldnames=needed);writer.writeheader();writer.writerows({k:r[k] for k in needed} for r in rows)
    return {'status':'ready','source':str(source),'source_sha256':sha(source),'grid_sizes':[640,800,960],'output':str(dest.relative_to(ROOT))}

def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--allow-incomplete',action='store_true');args=parser.parse_args();status={'run_root':str(ROOT),'cases':[]}
    for label,model,na,sigma in CASES:
        try:result=prepare_case(label,model,na,sigma)
        except (FileNotFoundError,ValueError,KeyError) as exc:result={'case':label,'status':'unavailable','reason':str(exc)}
        status['cases'].append(result);print(label,result['status'],result.get('reason',''))
    try:status['grid_pe']=prepare_grid()
    except (FileNotFoundError,ValueError,KeyError) as exc:status['grid_pe']={'status':'unavailable','reason':str(exc)}
    status['complete']=all(x['status']=='ready' for x in status['cases']) and status['grid_pe']['status']=='ready';atomic_json(OUT/'preparation_status.json',status)
    print('Preparation complete:',status['complete']);return 0 if status['complete'] or args.allow_incomplete else 1
if __name__=='__main__':raise SystemExit(main())
