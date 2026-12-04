# Index of the derivatives of the appendix cases.
from pathlib import Path
import json,hashlib,time,uuid
ROOT=Path(__file__).resolve().parents[1]
def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def main():
 candidates={}
 for sd in ['0.001','0.0025','0.005','0.01','0.05','0.1']:
  label='sd'+sd;model=ROOT/'results/na800'/label
  if sd=='0.1' or not (model/'model.npz').exists():model=ROOT/'output/kv_variants'/label
  candidates[label]=(model,ROOT/'output/knot_table_kv'/label/'derivatives.json')
 candidates['na800']=candidates['sd0.005']
 for n in [400,800,1600,3200,9000,10000]:
  label='low001_na'+str(n);analysis=ROOT/'analysis/grid_derivatives_sd0p001'
  model=candidates['sd0.001'][0] if n==800 else analysis/('na'+str(n))
  candidates[label]=(model,analysis/('na'+str(n))/'derivatives.json')
 for n in [400,1600,3200,9000,10000]:candidates['na'+str(n)]=(ROOT/'output/kv_variants'/('na'+str(n)),ROOT/'output/knot_table_kv'/('na'+str(n))/'derivatives.json')
 ready={};missing={}
 for label,(case,coeff) in candidates.items():
  needed=[case/'model.npz',case/'model_metadata.json',coeff]
  if not all(p.exists() for p in needed):missing[label]=[str(p.relative_to(ROOT)) for p in needed if not p.exists()];continue
  d=json.loads(coeff.read_text());meta=json.loads((case/'model_metadata.json').read_text());digest=sha(case/'model.npz')
  if label.startswith('low001_na') and 'knot' not in d:
   missing[label]=['analysis cache awaiting production provenance normalization'];continue
  if d.get('model_sha256',d.get('source_model_sha256'))!=digest:raise RuntimeError(f'{label}: model SHA mismatch')
  if Path(d['case']).resolve()!=case.resolve():raise RuntimeError(f'{label}: source case mismatch')
  if d.get('n_a')!=meta['na'] or d.get('sd')!=meta['sigma'] or d['annual_gdp']!=meta['annual_gdp']:raise RuntimeError(f'{label}: model dimensions/noise/units mismatch')
  if set(d['knot'])!={'C1','C2','C3','C4'}:raise RuntimeError(f'{label}: expected exactly C1-C4')
  ready[label]=dict(model_case=case.relative_to(ROOT).as_posix(),derivatives_file=coeff.relative_to(ROOT).as_posix(),model_sha256=digest,derivative_sha256=sha(coeff))
 out=ROOT/'output/appendix_tables/derivative_index.json';out.parent.mkdir(parents=True,exist_ok=True)
 data=dict(cases=ready,missing=missing,updated_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),data_scope='Saved models of this run and exact frozen-baseline variants only; no other-folder fallback')
 temp=out.with_name('.derivative_index_'+uuid.uuid4().hex+'.tmp');temp.write_text(json.dumps(data,indent=2))
 for attempt in range(200):
  try:temp.replace(out);break
  except PermissionError:
   if attempt==199:raise
   time.sleep(.1)
 print(json.dumps(dict(index=str(out),ready=list(ready),missing=list(missing))))
if __name__=='__main__':main()
