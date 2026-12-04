# Tables A.1–A.4 (calibration).
from pathlib import Path
import csv,json,re,hashlib
import numpy as np
from datetime import datetime, timezone
ROOT=Path(__file__).resolve().parents[1]
INPUTS=ROOT/'inputs/appendix_tables'
OUT=ROOT/'output/appendix_tables'
CAL=ROOT/'results/calibration'
records=[]
def read(path):return json.loads(path.read_text(encoding='utf-8'))
def source_id(path):return str(path.relative_to(ROOT))
def add(table,row,column,raw,old,new,path,field,kind):
    records.append(dict(table=table,row=row,column=column,raw_value=float(raw),old_display=old,new_display=new,display_changed=old!=new,source=source_id(path),source_field=field,classification=kind,source_sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
def plain(value):return re.sub(r'\\[A-Za-z]+|[${}^\\]','',value).strip()
def main():
    records.clear()
    OUT.mkdir(exist_ok=True);tables=[(INPUTS/f'table_a{i}_layout.tex').read_text(encoding='utf-8') for i in range(1,5)]
    empirical=INPUTS/'psid_empirical_moments.csv'
    with empirical.open(newline='',encoding='utf-8') as f:rows=list(csv.DictReader(f))
    lines=tables[0].splitlines()
    for row in rows:
        lag=row['lag']
        i=next(i for i,line in enumerate(lines) if re.match(r'^\s*'+re.escape(lag)+r'\s*&',line))
        cells=lines[i].split('&');newcells=[]
        for cell,(key,fmt) in zip(cells[1:],[('m2','.3f'),('m4','.3f'),('kurtosis','.2f')]):
            value=float(row[key]);display=format(value,fmt);old=plain(cell.replace(r'\\',''))
            add('A.1',lag,key,value,old,display,empirical,key,'fixed empirical input');newcells.append(display)
        lines[i]=lag+' & '+' & '.join(newcells)+r' \\'
    tables[0]='\n'.join(lines)+'\n'
    manifest_file=ROOT/'income_processes/income_a2r3_estarr_tauchen_noise0_discretization_manifest.json';manifest=read(manifest_file);validation=manifest['validation'];assert validation['passed'];income=ROOT/'income_processes/income_a2r3_estarr_tauchen_noise0.mat';assert hashlib.sha256(income.read_bytes()).hexdigest()==manifest['sha256']
    params=validation['parameters'];fields=[('AR(1) persistence','rho',params['rho'],'.3f'),('Persistent shock variance','s2_eta',params['s2_eta'],'.4f'),('Transitory shock variance','s2_eps',params['s2_eps'],'.4f'),('Persistent arrival rate','lam_eta',params['lam_eta'],'.3f'),('Transitory arrival rate','lam_eps',params['lam_eps'],'.3f'),('Persistent states','n_persistent',validation['n_persistent'],'.0f'),('Transitory states','n_transitory',validation['n_transitory'],'.0f'),('Discrete income nodes','n_states',validation['n_states'],'.0f')]
    lines=tables[1].splitlines()
    for label,key,value,fmt in fields:
        i=next(i for i,line in enumerate(lines) if line.strip().startswith(label) and '&' in line);cells=lines[i].split('&');old=plain(cells[-1].replace(r'\\',''));new=format(value,fmt);cells[-1]=' '+new+r' \\';lines[i]='&'.join(cells);add('A.2',label,'Value',value,old,new,manifest_file,('validation.parameters.' if key in params else 'validation.')+key,'fixed imported input')
    tables[1]='\n'.join(lines)+'\n'
    baseline=CAL/'baseline/calibration.json';arrival=ROOT/'results/paper_review/arrivals/income_estarr_h237_e250_noise0/review_summary.json'
    scenarios=[('Baseline',baseline,None),('lambda_epsilon=0.25',arrival,None),('No beta heterogeneity, A/Y=1',CAL/'repA1/calibration.json',None),('No beta heterogeneity, A/Y=4',CAL/'repA4/calibration.json',None),('Stochastic beta',CAL/'stochbeta/calibration.json',None),('Finite lives',CAL/'mort/calibration.json',None),('Lower transfers',CAL/'halftr/calibration.json',None),('Natural debt limit',CAL/'ndl/calibration.json',None),('Endogenous labor',CAL/'labor/calibration.json',None),('ARS income process',CAL/'ars/calibration.json',None)]
    lines=tables[2].splitlines();indices=[i for i,line in enumerate(lines) if not line.lstrip().startswith('%') and len(line.split('&'))==5 and line.split('&')[0].strip()!='Scenario'];assert len(indices)==10
    for i,(label,path,_) in zip(indices,scenarios):
        d=read(path);assert d.get('converged',d.get('calibrated',False)),path;moments=d.get('moments',d);values=[d['beta_mean'],d['beta_sd'],moments['mpc_1000'],moments['assets_to_annual_gdp']];cells=lines[i].split('&');oldcells=[plain(x.replace(r'\\','')) for x in cells[1:]];new=[f'{values[0]:.3f}',('0' if values[1]==0 else f'{values[1]:.3f}'),f'{values[2]:.2f}',f'{values[3]:.2f}'];printed=new.copy()
        if label=='Stochastic beta':printed[1]+='$^\\dagger$'
        lines[i]=cells[0].strip()+' & '+' & '.join(printed)+r' \\'
        for key,raw,old,text in zip(['beta_mean','beta_sd','mpc_1000','assets_to_annual_gdp'],values,oldcells,new):add('A.3',label,key,raw,old.replace('dagger','').strip(),text,path,key if key in d else 'moments.'+key,'calibrated parameter' if key.startswith('beta') else 'achieved current-model moment')
    stochastic_file=CAL/'stochbeta/calibration.json';stoch=read(stochastic_file);weights=np.array([1,4,6,4,1])/16;support=np.array(stoch['beta_grid']);mean=float(weights@support);sd=float(np.sqrt(weights@((support-mean)**2)))
    oldnote=r'(about $0.995$), the realized support is $[0.925,\,0.995]$, with realized mean $0.976$ and standard deviation $0.020$.'
    newnote=f'(about ${stoch["beta_max"]:.3f}$), the realized support is $[{support.min():.3f},\\,{support.max():.3f}]$, with realized mean ${mean:.3f}$ and standard deviation ${sd:.3f}$.'
    a3='\n'.join(lines)+'\n';assert oldnote in a3;a3=a3.replace(oldnote,newnote);tables[2]=a3
    for label,value,old in [('beta_max',stoch['beta_max'],'0.995'),('support_min',support.min(),'0.925'),('support_max',support.max(),'0.995'),('realized_mean',mean,'0.976'),('realized_sd',sd,'0.020')]:add('A.3','Stochastic beta note',label,value,old,f'{value:.3f}',stochastic_file,'beta_grid and stationary weights (1,4,6,4,1)/16','derived from current calibrated support')
    assert stoch['n_beta']==5 and abs(stoch['beta_rho']-0.99)<1e-12
    add('A.3','Stochastic beta note','persistence',stoch['beta_rho'],'0.99','0.99',stochastic_file,'beta_rho','fixed current scenario input')
    mort_file=CAL/'mort/calibration.json';mort=read(mort_file);annual_mortality=1-(1-mort['delta'])**4
    assert abs(annual_mortality-0.02)<1e-12
    add('A.3','Finite lives note','annual mortality percent',100*annual_mortality,'2','2',mort_file,'100*(1-(1-delta)^4)','derived from current scenario input')
    half_file=CAL/'halftr/calibration.json';half=read(half_file);assert abs(half['transfer']/stoch['transfer']-0.5)<1e-12
    add('A.3','Lower transfers note','baseline transfer fraction',half['transfer']/stoch['transfer'],'0.5','0.5',half_file,'transfer / baseline transfer 0.14','fixed current scenario input')
    ndl_file=CAL/'ndl/calibration.json';ndl=read(ndl_file);assert abs(ndl['ndl_alpha']-0.001)<1e-12 and ndl['transfer']==0
    add('A.3','Natural debt limit note','quarterly zero-income percent',100*ndl['ndl_alpha'],'0.1','0.1',ndl_file,'100*ndl_alpha','fixed current scenario input')
    add('A.3','Natural debt limit note','transfer',ndl['transfer'],'0','0',ndl_file,'transfer','fixed current scenario input')
    labor_file=CAL/'labor/calibration.json';labor=read(labor_file);assert labor['labor'] and labor['frisch']==1
    add('A.3','Endogenous labor note','Frisch elasticity',labor['frisch'],'1','1',labor_file,'frisch','fixed current scenario input')
    ge_file=ROOT/'results/paper_review/revised_results/GE/cases/ge1_baseline/transfer_0.01/metadata.json';ge=read(ge_file);assert ge['success'];ss=ge['steady_state'];p=ge['parameters'];G=p['tau']*ss['Y']-ss['r']*ss['B']-ss['Tr'];assert abs(G-(ss['Y']-ss['C']))<1e-9;chi=(1-p['tau'])*ss['C']**(-1/p['eis'])/ss['Y']**(1/p['frisch']);values=[ss['B'],(1+ss['r'])**4-1,ss['pi'],p['kappa'],p['frisch'],p['phi_pi'],p['rho_fiscal'],G,ss['Tr'],p['tau'],chi];formats=['.0f','.2f','.0f','.2f','.0f','.1f','.0f','.3f','.2f','.3f','.2f'];fields=['steady_state.B','(1+steady_state.r)^4-1','steady_state.pi','parameters.kappa','parameters.frisch','parameters.phi_pi','parameters.rho_fiscal','tau*Y-r*B-Tr','steady_state.Tr','parameters.tau','(1-tau)*C^(-1/eis)/Y^(1/frisch)'];kinds=['current steady-state level','fixed rate input, annualized','fixed steady-state target','fixed model input','fixed model input','fixed model input','fixed model input','derived current steady state','fixed transfer input','fixed tax-rate input','derived current steady state'];lines=tables[3].splitlines();indices=[i for i,line in enumerate(lines) if not line.lstrip().startswith('%') and line.lstrip().startswith('$') and len(line.split('&'))==3];assert len(indices)==11
    for i,value,fmt,field,kind in zip(indices,values,formats,fields,kinds):
        cells=lines[i].split('&');old=cells[1].strip();new=format(value,fmt);cells[1]=' '+new+' ';lines[i]='&'.join(cells);add('A.4',cells[0].strip(),'Value',value,old,new,ge_file,field,kind)
    tables[3]='\n'.join(lines)+'\n'
    for i,table in enumerate(tables,1):(OUT/f'table_a{i}.tex').write_text('% Verified against cached results or retained source inputs.\n'+table,encoding='utf-8')
    report={'tables':['A.1','A.2','A.3','A.4'],'numerical_model_solves':0,'raw_empirical_microdata_verification':False,'fixed_empirical_note':'PSID empirical moments retained from their cited source input; no raw microdata is present for a new empirical re-estimation.','records':records,'displayed_change_count':sum(r['display_changed'] for r in records)}
    report['generated_utc']=datetime.now(timezone.utc).isoformat()
    report['root']=str(ROOT)
    report['generator']=source_id(Path(__file__).resolve())
    report['outputs']=[{'path':source_id(OUT/f'table_a{i}.tex'),'sha256':hashlib.sha256((OUT/f'table_a{i}.tex').read_bytes()).hexdigest()} for i in range(1,5)]
    report['income_mat_verification']={'path':source_id(income),'sha256':manifest['sha256'],'matches_discretization_manifest':True}
    report['source_inputs']=[{'path':path,'sha256':hashlib.sha256((ROOT/path).read_bytes()).hexdigest()} for path in sorted({r['source'] for r in records}|{source_id(INPUTS/f'table_a{i}_layout.tex') for i in range(1,5)}|{source_id(INPUTS/'psid_empirical_moments.provenance.json')})]
    (OUT/'appendix_a_value_provenance.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    (OUT/'appendix_a_manifest.json').write_text(json.dumps({k:v for k,v in report.items() if k!='records'},indent=2),encoding='utf-8')
    with (OUT/'appendix_a_value_provenance.csv').open('w',newline='',encoding='utf-8') as f:w=csv.DictWriter(f,fieldnames=list(records[0]));w.writeheader();w.writerows(records)
    print('Wrote A.1-A.4 and',len(records),'value-level provenance records; displayed changes:',report['displayed_change_count']);print('GE G:',G,'chi:',chi)
if __name__=='__main__':main()
