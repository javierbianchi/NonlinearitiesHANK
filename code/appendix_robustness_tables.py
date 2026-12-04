# Tables C.2–C.3 (numerical robustness), checked against the saved cases.
from __future__ import annotations
import argparse,csv,hashlib,json,math,re,sys
from pathlib import Path
from decimal import Decimal, ROUND_HALF_UP
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
INPUTS=ROOT/'inputs/appendix_tables'
BASE=ROOT/'results/na800/sd0.005'
ANALYSIS=ROOT/'analysis/grid_derivatives_sd0p001'
PENDING=r'\textit{pending}'

class CacheError(ValueError): pass

def sha(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def arrsha(value): return hashlib.sha256(np.ascontiguousarray(value).tobytes()).hexdigest()
def finite(value,name):
    try: result=float(value)
    except (ValueError,TypeError): raise CacheError(f'{name}: expected a number, got {value!r}')
    if not math.isfinite(result): raise CacheError(f'{name}: must be finite')
    return result

def local_path(value):
    p=Path(value)
    p=(p if p.is_absolute() else ROOT/p).resolve()
    if not p.is_relative_to(ROOT.resolve()): raise CacheError(f'Source is outside this run: {p}')
    return p

def fixed3(value):
    text=f'{float(value):.3f}'
    return '0.000' if float(text)==0 else text

def styled(text,first,math_mode=True):
    if r'\bnum' in first:
        return r'\bnum{'+(r'\bneg '+text[1:] if text.startswith('-') else text)+'}'
    if r'\mathbf' in first: return r'$\mathbf{'+text+'}$'
    return '$'+text+'$' if math_mode else text

def case_key(sigma,na):
    if na==800:return f'sd{sigma:g}'
    if math.isclose(sigma,.001,abs_tol=1e-15):return f'low001_na{na}'
    return f'na{na}'

def parse_row(line,panel,low=False):
    if line.lstrip().startswith('%'):return None
    cells=line.split('&')
    if len(cells)!=(5 if low or panel=='coefficients' else 8):return None
    first=cells[0].strip()
    match=re.search(r'\d+(?:\.\d+)?',first.replace('{,}','').replace(',',''))
    if not match:return None
    return first,float(match.group())

class CaseSources:
    def __init__(self,index_path):
        self.index={};self.cache={};self.evidence=[]
        if index_path.exists():
            index=json.loads(index_path.read_text(encoding='utf-8-sig'))
            self.index=index.get('cases',index)
        self.base_meta=json.loads((BASE/'model_metadata.json').read_text())
        with np.load(BASE/'model.npz') as z:self.base={k:z[k].copy() for k in z.files}

    def locations(self,sigma,na,explicit=None):
        key=case_key(sigma,na)
        spec=explicit or self.index.get(key) or self.index.get(f'sd{sigma:g}_na{na}')
        if spec:
            return local_path(spec['derivatives_file']),local_path(spec['model_case'])
        if math.isclose(sigma,.001,abs_tol=1e-15) and (ANALYSIS/f'na{na}/derivatives.json').exists():
            model=ROOT/f'results/na800/sd{sigma:g}' if na==800 else ANALYSIS/f'na{na}'
            return ANALYSIS/f'na{na}/derivatives.json',model
        deriv=ROOT/'output/knot_table_kv'/key/'derivatives.json'
        model=(ROOT/f'results/na800/sd{sigma:g}') if na==800 else ROOT/'output/kv_variants'/key
        if not model.exists() and na==800:model=ROOT/'output/kv_variants'/key
        return deriv,model

    def get(self,sigma,na,explicit=None):
        dp,mp=self.locations(sigma,na,explicit)
        token=(str(dp),str(mp),sigma,na)
        if token in self.cache:return self.cache[token]
        for f in [dp,mp/'model.npz',mp/'model_metadata.json']:
            if not f.is_file():raise CacheError(f'{case_key(sigma,na)}: missing {f.relative_to(ROOT)}')
        d=json.loads(dp.read_text(encoding='utf-8-sig'));meta=json.loads((mp/'model_metadata.json').read_text())
        for label,got,want in [('model sigma',meta.get('sigma',meta.get('sd')),sigma),('model na',meta.get('na',meta.get('n_a')),na),('derivative sigma',d.get('sd',d.get('sigma')),sigma),('derivative na',d.get('n_a',d.get('na')),na)]:
            if not math.isclose(finite(got,label),want,rel_tol=0,abs_tol=1e-13):raise CacheError(f'{dp}: wrong {label}: {got}; expected {want}')
        if meta.get('interpolation')!='linear':raise CacheError(f'{mp}: expected linear policy interpolation')
        for name in ['r','transfer','annual_gdp']:
            if not math.isclose(finite(meta.get(name),name),float(self.base_meta[name]),rel_tol=0,abs_tol=1e-13):raise CacheError(f'{mp}: {name} differs from frozen baseline')
        if not math.isclose(float(meta.get('mu',float('nan'))),-.5*sigma*sigma,rel_tol=0,abs_tol=1e-15):raise CacheError(f'{mp}: noise mean normalization does not match sigma')
        with np.load(mp/'model.npz') as z: arrays={k:z[k].copy() for k in z.files}
        for name in ['beta','beta_weights','P','pz','base','q']:
            a,b=arrays[name],self.base[name]
            if a.shape!=b.shape or not np.allclose(a,b,rtol=0,atol=1e-12):raise CacheError(f'{mp}: {name} differs from frozen baseline calibration/income inputs')
        a=arrays['a'];base_a=self.base['a']
        if a.shape!=(na,) or not np.all(np.diff(a)>0):raise CacheError(f'{mp}: wrong/nonmonotone asset grid')
        amin,amax=float(base_a[0]),float(base_a[-1]);ubar=np.log(1+np.log(1+amax-amin));want=amin+np.exp(np.exp(np.linspace(0,ubar,na))-1)-1;want[0],want[-1]=amin,amax
        if not np.allclose(a,want,rtol=1e-13,atol=1e-10):raise CacheError(f'{mp}: asset grid is not the plain double-exponential grid')
        if d.get('grid_rule','double_exponential')!='double_exponential':raise CacheError(f'{dp}: derivative grid rule is not double_exponential')
        model_hash=sha(mp/'model.npz')
        if d.get('model_sha256') and d['model_sha256']!=model_hash:raise CacheError(f'{dp}: derivative model SHA256 does not match saved model')
        for name,digest in d.get('input_array_sha256',{}).items():
            if name not in arrays or arrsha(arrays[name])!=digest:raise CacheError(f'{dp}: mismatched provenance hash for {name}')
        for name,arr in [('grid_sha256',a),('beta_sha256',arrays['beta'])]:
            if d.get(name) and d[name]!=arrsha(arr):raise CacheError(f'{dp}: mismatched {name}')
        raw=d.get('knot',d.get('C'))
        if not isinstance(raw,dict):raise CacheError(f'{dp}: no same-case knot derivative mapping')
        c={n:finite(raw.get(f'C{n}',raw.get(str(n))),f'C{n}') for n in range(1,5)}
        if c[1]<=0:raise CacheError(f'{dp}: marginal MPC C1 must be positive')
        b={n:25*.04**n*c[n]/math.factorial(n) for n in range(1,5)}
        if 'b' in d:
            for n in range(1,5):
                got=finite(d['b'].get(str(n),d['b'].get(f'b{n}')),f'b{n}')
                if not math.isclose(got,b[n],rel_tol=1e-11,abs_tol=1e-12):raise CacheError(f'{dp}: b{n} normalization disagrees with same-case derivatives')
        evidence={'case':case_key(sigma,na),'sigma_N':sigma,'n_a':na,'model_case':str(mp),'derivatives_file':str(dp),'source_model_sha256':model_hash,'derivatives_sha256':sha(dp),'grid_sha256':arrsha(a),'frozen_beta_sha256':arrsha(arrays['beta']),'method':'knot','b':b}
        result={'b':b,'C':c,'d':d,'evidence':evidence};self.cache[token]=result;self.evidence.append(evidence);return result

def metric_rows(path):
    if not path.exists():return {},f'missing C.1 metrics: {path.relative_to(ROOT)}'
    required={'sigma_N','n_a','constrained_share','lnl_0p25','lnl_1','lnl_10','linear_better_above_T2','linear_better_above_T3','linear_better_above_T4','model_case','derivatives_file','source_model_sha256','derivatives_sha256'}
    with path.open(newline='',encoding='utf-8-sig') as f:
        reader=csv.DictReader(f)
        if not required.issubset(reader.fieldnames or []):raise CacheError(f'C.1 metrics lacks columns {sorted(required-set(reader.fieldnames or []))}')
        out={}
        for row in reader:
            key=(finite(row['sigma_N'],'sigma_N'),int(finite(row['n_a'],'n_a')))
            if key in out:raise CacheError(f'Duplicate C.1 model row {key}')
            out[key]=row
    return out,None

def check_metric(row,source):
    e=source['evidence'];d=source['d']
    for name in ['source_model_sha256','derivatives_sha256']:
        if row[name]!=e[name]:raise CacheError(f'C.1 {e["case"]}: {name} does not bind metrics to validated sources')
    if row.get('method','knot')!='knot' or row.get('grid_rule','double_exponential')!='double_exponential':raise CacheError(f'C.1 {e["case"]}: wrong derivative method or grid rule')
    share=finite(row['constrained_share'],'constrained_share')
    if not 0<=share<=1:raise CacheError('C.1 constrained_share must be a fraction in [0,1]')
    if 'constrained_share' in d and not math.isclose(share,float(d['constrained_share']),rel_tol=0,abs_tol=1e-9):raise CacheError('C.1 constrained share disagrees with derivative cache')
    vals=[f'{100*share:.1f}']
    for name in ['lnl_0p25','lnl_1','lnl_10']:
        value=finite(row[name],name)
        if value<=0:raise CacheError(f'{name} must be positive')
        vals.append(f'{value:.2f}')
    for n in [2,3,4]:
        raw=row[f'linear_better_above_T{n}'];status=row.get(f'threshold_status_T{n}','crossing')
        if status=='no_crossing':
            top=finite(row.get('threshold_search_max_pct'),'threshold_search_max_pct');vals.append(r'$>'+f'{top:g}'+r'$')
        else:
            value=finite(raw,f'linear_better_above_T{n}')
            if value<=0:raise CacheError('C.1 threshold must be positive, in % annual GDP')
            if row.get('threshold_search_min_pct') and value<float(row['threshold_search_min_pct']):raise CacheError('C.1 threshold lies below declared search range')
            if row.get('threshold_search_max_pct') and value>float(row['threshold_search_max_pct']):raise CacheError('C.1 threshold lies above declared search range')
            vals.append(f'{value:.3g}')
    return vals


def tracked_cell(new,old):
    safe=lambda text:text.replace(r'\bneg',r'\protect\bneg')
    if old is None:return r'\added[id=CL]{'+safe(new)+'}'
    if new==old:return new
    return r'\replaced[id=CL]{'+safe(new)+'}{'+safe(old)+'}'

def render(layout,kind,get_values,problems):
    panel='sd';out=[]
    count=8 if kind==1 else 5
    for line in layout.splitlines():
        if 'A. Noise shock' in line:panel='sd'
        elif 'B. Asset grid' in line:panel='na'
        if line.lstrip().startswith('%') and len(line.split('&'))==count:continue
        parsed=parse_row(line,'metrics' if kind==1 else 'coefficients',low=kind==3)
        if parsed:
            first,value=parsed
            sigma,na=(.001,int(value)) if kind==3 else ((value,800) if panel=='sd' else (.005,int(value)))
            try:values=get_values(sigma,na)
            except (CacheError,KeyError,OSError,ValueError) as exc:
                problems.append(f'Table C.{kind}, {case_key(sigma,na)}: {exc}');values=None
            cells=[PENDING]*(7 if kind==1 else 4) if values is None else [styled(t,first,math_mode=kind!=1) for t in values]
            line=first+' & '+' & '.join(cells)+r' \\'
        out.append(line)
    return '\n'.join(out)+'\n'


def same_case_coefficients_table(table, coefficients):
    out=[];panel='sd';rows=0
    for line in table.splitlines():
        if line.startswith(r'\vspace{5pt}'):break
        if 'A. Noise shock' in line:
            panel='sd'
            line=line.replace(r'($n_a=800$, except baseline $b_4^\dagger$)',r'($n_a=800$)')
        elif 'B. Asset grid' in line:panel='na'
        parsed=parse_row(line,'coefficients')
        if parsed:
            first,value=parsed
            values=coefficients(value,800) if panel=='sd' else coefficients(.005,int(value))
            line=first+' & '+' & '.join(styled(t,'',math_mode=True) for t in values)+r' \\'
            rows+=1
        out.append(line)
    if rows!=12:raise CacheError(f'C.2 expected twelve active rows, got {rows}')
    note=(r'\emph{Note:} The Taylor expansion is $\Delta C_0(s)\simeq\sum_{n=1}^{4}b_ns^n$, '
          r'where $b_n=25(0.04)^n\mathcal C_0^{(n)}(0)/n!$ and both the transfer $s$ and '
          r'the response are in percent of annual GDP. All four coefficients in each row use '
          r'the noise shock and asset grid indicated for that row. Coefficients are displayed '
          r'to three decimal places; curves use unrounded values.')
    out.extend([r'\vspace{5pt}',r'\parbox{0.97\linewidth}{\footnotesize '+note+r'}',r'\end{table}'])
    return '\n'.join(out)+'\n'


def plain_table_presentation(text, kind):
    def argument(value,pos):
        if value[pos]!='{':raise CacheError('Malformed table markup argument')
        depth=1;i=pos+1
        while depth and i<len(value):
            if value[i]=='{' and value[i-1]!='\\':depth+=1
            elif value[i]=='}' and value[i-1]!='\\':depth-=1
            i+=1
        if depth:raise CacheError('Unbalanced table markup')
        return value[pos+1:i-1],i
    pattern=re.compile(r'\\(added|deleted|replaced)(?:\[[^\]]*\])?\{')
    def accepted(value):
        out=[];pos=0
        while (match:=pattern.search(value,pos)):
            out.append(value[pos:match.start()]);new,end=argument(value,match.end()-1)
            if match[1]=='replaced':unused,end=argument(value,end)
            if match[1]!='deleted':out.append(accepted(new))
            pos=end
        out.append(value[pos:]);return ''.join(out)
    text=accepted(text).replace(r'\protect\bneg','-').replace(r'\bneg','-')
    text=re.sub(r'-\s+(?=\d)','-',text)
    bold=re.compile(r'\\(?:bnum|mathbf|boldsymbol)\{')
    while (match:=bold.search(text)):
        value,end=argument(text,match.end()-1)
        text=text[:match.start()]+value+text[end:]
    text=text.replace('Bold: baseline results, with','Baseline results use').replace('Bold: baseline (','Baseline (')
    if kind==1:
        out=[]
        for line in text.splitlines():
            parsed=parse_row(line,'metrics')
            if parsed:
                cells=line.split('&')
                for i in range(1,8):
                    match=re.search(r'-?\d+(?:\.\d+)?',cells[i])
                    if not match:raise CacheError('C.1 result cell lacks a number')
                    value=str(Decimal(match[0]).quantize(Decimal("0.01"),rounding=ROUND_HALF_UP))
                    cells[i]=cells[i][:match.start()]+value+cells[i][match.end():]
                line='&'.join(cells)
            out.append(line)
        text='\n'.join(out)+'\n'
    if re.search(r'\\(?:added|deleted|replaced|bnum|bneg|mathbf|boldsymbol)(?:\[|\{|\b)',text):
        raise CacheError('Table unexpectedly retains tracking or numerical bold formatting')
    return text


def baseline_fine_fourth_tables(tables,c1,c2,mixed):
    lower=c1(.005,800);fine=c1(.005,10000)
    fine_cutoff=f"{finite(mixed['upper_crossing_pct'],'mixed baseline upper crossing'):.3g}"
    out=[];panel='sd'
    for line in tables[0].splitlines():
        if 'A. Noise shock' in line:
            panel='sd'
            line=line.replace(r'($n_a=800$)',tracked_cell(r'($n_a=800$, except $\dagger$)',r'($n_a=800$)'))
        elif 'B. Asset grid' in line:panel='na'
        parsed=parse_row(line,'metrics')
        if parsed:
            first,value=parsed
            if (panel=='sd' and value==.005) or (panel=='na' and value in (800,10000)):
                vals=list(lower if panel=='sd' or value==800 else fine)
                cells=[]
                for i,text in enumerate(vals):
                    bold=(panel=='sd' or (value==800 and i<6) or (value==10000 and i==6))
                    if panel=='sd' and i==6:text=fine_cutoff
                    cell=styled(text,r'\bnum{0}' if bold else '',math_mode=False)
                    if panel=='sd' and i==6:cell+=r'\ensuremath{^{\dagger}}'
                    cells.append(cell)
                if panel=='na' and value==10000:first=tracked_cell(r'\bnum{10{,}000}',first)
                line=first+' & '+' & '.join(cells)+r' \\'
        out.append(line)
    c1tex='\n'.join(out)+'\n'
    old_scope=r'Bold: baseline ($\sigma_N=0.005$, $n_a=800$).'
    new_scope=(r'Bold: baseline results, with $\sigma_N=0.005$, $n_a=800$ for the nonlinear response '
               r'and orders one through three, and $n_a=10{,}000$ for order four. '
               r'The dagger marks the baseline fourth-order cutoff: its complete polynomial uses the '
               r'$10{,}000$-point coefficients and is compared with the $800$-point nonlinear and linear '
               r'responses. This is the upper accuracy crossing. In Panel B, each cutoff instead '
               r'compares responses computed on the grid indicated by its row.')
    if old_scope not in c1tex:raise CacheError('C.1 baseline scope sentence missing')
    c1tex=c1tex.replace(old_scope,tracked_cell(new_scope,old_scope))
    c2tex=same_case_coefficients_table(tables[1],c2)
    return [c1tex,c2tex,tables[2]]


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--metrics-csv',type=Path,default=ROOT/'output/appendix_tables/table_c1_metrics.csv')
    parser.add_argument('--derivative-index',type=Path,default=ROOT/'output/appendix_tables/derivative_index.json')
    parser.add_argument('--low-noise-csv',type=Path,default=ANALYSIS/'grid_derivatives_sd0p001.csv')
    parser.add_argument('--output-dir',type=Path)
    parser.add_argument('--preview',action='store_true',help='Write pending cells instead of old values; default destination is appendix_tables_preview.')
    args=parser.parse_args(argv);problems=[]
    try:
        sources=CaseSources(local_path(args.derivative_index));metrics,missing=metric_rows(local_path(args.metrics_csv))
        if missing:problems.append(missing)
        with local_path(args.low_noise_csv).open(newline='',encoding='utf-8-sig') as f:low={int(r['na']):r for r in csv.DictReader(f)}
        def c1(sigma,na):
            if (sigma,na) not in metrics:raise CacheError('numerical metrics row is missing')
            row=metrics[(sigma,na)];source=sources.get(sigma,na,row);return check_metric(row,source)
        coefficient_rows={}
        def c2(sigma,na):
            source=sources.get(sigma,na);e=source['evidence']
            coefficient_rows[(sigma,na)]={
                'case_label':case_key(sigma,na),'sigma_N':sigma,'n_a':na,
                **{f'C{n}':source['C'][n] for n in range(1,5)},
                **{f'b{n}':source['b'][n] for n in range(1,5)},
                **{k:e[k] for k in ['model_case','derivatives_file','source_model_sha256','derivatives_sha256','grid_sha256','method']}}
            return [fixed3(source['b'][n]) for n in range(1,5)]
        def c3(sigma,na):
            row=low[na]
            if not math.isclose(finite(row['sigma'],'C.3 sigma'),.001,rel_tol=0,abs_tol=1e-15):raise CacheError('C.3 CSV row has wrong sigma')
            indexed=sources.index.get(f'low001_na{na}')
            if indexed:
                spec=indexed
            else:
                dp=ANALYSIS/f'na{na}/derivatives.json'
                primary=ROOT/'results/na800/sd0.001'
                mp=(primary if (primary/'model.npz').is_file() else ROOT/'output/kv_variants/sd0.001') if na==800 else ANALYSIS/f'na{na}'
                spec={'derivatives_file':str(dp),'model_case':str(mp)}
            source=sources.get(sigma,na,spec)
            for n in range(1,5):
                if not math.isclose(finite(row[f'C{n}'],f'C.3 C{n}'),source['C'][n],rel_tol=1e-11,abs_tol=1e-11):raise CacheError(f'C.3 CSV C{n} disagrees with derivative JSON')
                if not math.isclose(finite(row[f'b{n}'],f'C.3 b{n}'),source['b'][n],rel_tol=1e-11,abs_tol=1e-11):raise CacheError(f'C.3 CSV b{n} disagrees with derivative normalization')
            return [fixed3(source['b'][n]) for n in range(1,5)]
        layouts=[(INPUTS/f'table_c{i}_layout.tex').read_text(encoding='utf-8') for i in range(1,4)]
        tables=[render(layouts[0],1,c1,problems),
                render(layouts[1],2,c2,problems),
                render(layouts[2],3,c3,problems)]
        from baseline_fourth_cutoff import prepare as prepare_baseline_fourth_cutoff
        mixed=prepare_baseline_fourth_cutoff(ROOT)
        tables=baseline_fine_fourth_tables(tables,c1,c2,mixed)
        tables=[plain_table_presentation(table,i) for i,table in enumerate(tables,1)]
        out=local_path(args.output_dir or ROOT/('output/appendix_tables_preview' if args.preview else 'output/appendix_tables'))
        manifest={'legacy_snapshot_used':False,'preview':args.preview,'complete':not problems,'coefficient_method':'same-case knot derivatives','coefficient_formula':'b_n=25*(0.04**n)*C_n/factorial(n)','measurement_decimals_C2_C3':3,'C1_metrics_source':str(local_path(args.metrics_csv)),'low_noise_source':str(local_path(args.low_noise_csv)),'cases':sources.evidence,'problems':problems}
        manifest.update(baseline_nonlinear_and_orders_one_to_three_n_a=800, baseline_fourth_order_n_a=10000, baseline_fourth_complete_coefficient_set=True, baseline_fourth_upper_crossing_pct=mixed['upper_crossing_pct'], baseline_fourth_cutoff_evidence=str(ROOT/'output/baseline_fourth_na10000_update/mixed_cutoff_validation.json'))
        manifest.update(C2_tracking=False, C2_columns=5, C2_baseline_panel_A_fourth_n_a=800, C2_baseline_panel_A_lower_orders_n_a=800, C2_baseline_panel_A_is_single_polynomial=True, C2_coefficient_rows_same_case=True, C1_result_decimals=2, numerical_bold=False)
        if problems and not args.preview:
            print('Refusing to replace appendix tables: inputs are incomplete or inconsistent.',file=sys.stderr)
            for item in problems:print('  '+item,file=sys.stderr)
            return 1
        out.mkdir(parents=True,exist_ok=True)
        for i,table in enumerate(tables,1):(out/f'table_c{i}.tex').write_text(table,encoding='utf-8')
        (out/'tables_c1_c3.tex').write_text('\n'.join(tables),encoding='utf-8')
        fields=['case_label','sigma_N','n_a','C1','C2','C3','C4','b1','b2','b3','b4',
                'model_case','derivatives_file','source_model_sha256','derivatives_sha256','grid_sha256','method']
        with (out/'knot_coefficients.csv').open('w',newline='',encoding='utf-8') as stream:
            writer=csv.DictWriter(stream,fieldnames=fields);writer.writeheader()
            writer.writerows(coefficient_rows[k] for k in sorted(coefficient_rows))
        manifest['full_precision_coefficients_file']=str(out/'knot_coefficients.csv')
        manifest['full_precision_unique_C2_cases']=len(coefficient_rows)
        (out/'formatting_manifest.json').write_text(json.dumps(manifest,indent=2),encoding='utf-8')
        print(f'Wrote {"explicit preview" if args.preview else "tables"} to {out}; {len(problems)} missing/invalid rows.')
        return 0
    except (CacheError,KeyError,OSError,ValueError,json.JSONDecodeError) as exc:
        print('Appendix table input error: '+str(exc),file=sys.stderr);return 1

if __name__=='__main__':raise SystemExit(main())
