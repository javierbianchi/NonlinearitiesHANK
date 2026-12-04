# Runs those two and saves the finite-difference Jacobian. `run_ge_paper.py`, `run_anticipated_income_ge.py` and `run_ge_fixed_share.py` use it; the analytical one from `household_jacobian.py` is used by the scenarios.
from __future__ import annotations
import os,argparse,json,time
from pathlib import Path
import numpy as np
from household_model import NoiseModel
from fd_jacobian import make_compiled_household,build_fd_news,INPUTS
from fake_news_jacobian import steady_forecasts,assemble
from household_jacobian import save_jacobians,_hash_arrays

WORK=Path(__file__).resolve().parents[1]

def reusable(out,model,T,step):
    meta=out.with_suffix('.json')
    if not(out.is_file() and meta.is_file()):return False
    saved=json.loads(meta.read_text(encoding='utf-8'))
    return(saved.get('T')==T and saved.get('step')==step and saved.get('n_a')==int(model.na)
           and saved.get('sigma')==float(model.sd) and saved.get('nodes')==int(model.nodes)
           and saved.get('inputs')==list(INPUTS) and saved.get('source_model_arrays_unchanged') is True
           and saved.get('source_array_hashes')==_hash_arrays(model))

def main():
    p=argparse.ArgumentParser(description="")
    p.add_argument('--model',type=Path,default=WORK/'results/na800/sd0.005')
    p.add_argument('--out',type=Path,default=WORK/'results/paper_review/household_jacobian_baseline_800_T200_fd_central_1e-6.npz')
    p.add_argument('--T',type=int,default=200)
    p.add_argument('--step',type=float,default=1e-6)
    p.add_argument('--workers',type=int,default=8)
    a=p.parse_args();started=time.perf_counter()
    model=NoiseModel.load(a.model)
    if reusable(a.out,model,a.T,a.step):
        print('reuse',a.out);return
    hh=make_compiled_household(model,a.T,workers=a.workers)
    try:
        E,_=steady_forecasts(hh,a.T)
        raw=build_fd_news(hh,T=a.T,inputs=INPUTS,step=a.step,scheme='centered',verbose=True)
        result,_=assemble(hh,raw,E,a.T)
        md=raw['metadata'];result['metadata']=dict(T=a.T,n_a=int(model.na),sigma=float(model.sd),nodes=hh.nodes,
            inputs=list(INPUTS),method='central finite-difference fake news',step=a.step,
            source_model_arrays_unchanged=md['source_model_arrays_unchanged'],source_array_hashes=md['source_array_hashes'],
            fd_metadata={k:v for k,v in md.items() if k!='source_array_hashes'},seconds=time.perf_counter()-started)
        save_jacobians(result,a.out)
    finally:
        hh.close()
    print('saved',a.out,'seconds',time.perf_counter()-started)

if __name__=='__main__':main()
