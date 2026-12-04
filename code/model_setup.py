# Builds the model inputs (asset grid, discount-factor grid, income, interest rate) and a fingerprint of them. A cached result is reused only if its fingerprint matches.
from __future__ import annotations

import argparse
from functools import lru_cache
import hashlib
import json
import os
from pathlib import Path

import numpy as np
from scipy.io import loadmat

from matlab_discretization_KV import ensure_kv_discretization


ARRAY_KEYS=("a","beta","beta_weights","P","pz","zlev","eps","q","base")

R_ANNUAL=.02
TAX_RATE=.274
TRANSFER=.14
ANNUAL_GDP=4.
EIS=1.
SIGMA=.005
N_BETA=5
MAX_A=4000.
N_SOURCE_A=200
ASSET_BOUNDARY_NODE=1e-5
US_ANNUAL_GDP_USD=21_540_000_000_000.0
US_HOUSEHOLD_COUNT=128_579_000.0
MPC_AMOUNT=1000./((US_ANNUAL_GDP_USD/US_HOUSEHOLD_COUNT)/4.)
INCOME_DIR=Path("income_processes")
INCOME_FILE="income_a2r3_estarr_tauchen_noise0.mat"
CALIBRATION_DIR=Path("results/calibration")


def quarterly_rate():
    return (1+R_ANNUAL)**.25-1


def beta_upper_bound(r=None,delta=0.):
    r=quarterly_rate() if r is None else float(r)
    return .9999/max(1.,(1+r)*(1-float(delta)))


def _file_hash(path):
    h=hashlib.sha256()
    with Path(path).open("rb") as stream:
        for part in iter(lambda:stream.read(1024*1024),b""):
            h.update(part)
    return h.hexdigest()


def _array_hash(array):
    array=np.ascontiguousarray(array,dtype=np.float64)
    h=hashlib.sha256(str(array.shape).encode())
    h.update(array.tobytes())
    return h.hexdigest()


def double_exponential_grid(amin,amax,n):
    ubar=np.log(1+np.log(1+amax-amin))
    return amin+np.exp(np.exp(np.linspace(0,ubar,n))-1)-1


def source_asset_grid(max_a=MAX_A,n=N_SOURCE_A,pins=(ASSET_BOUNDARY_NODE,MPC_AMOUNT)):
    grid=double_exponential_grid(0.,float(max_a),int(n))
    reserved=set()
    for point in map(float,pins):
        if point==ASSET_BOUNDARY_NODE and grid[0]<point<grid[1]:
            grid=np.delete(np.insert(grid,1,point),-2)
            reserved.add(1)
            continue
        for idx in np.argsort(np.abs(grid-point)):
            idx=int(idx)
            if idx in reserved or idx==0 or idx==len(grid)-1:
                continue
            if grid[idx-1]<=point<=grid[idx+1]:
                grid[idx]=point
                reserved.add(idx)
                break
        else:
            raise ValueError(f"Cannot pin asset point {point}")
    if np.any(np.diff(grid)<=0):
        raise RuntimeError("Asset grid is not strictly increasing")
    return grid


GRID_RULE="double_exponential"


def refine_source_grid(source, n_a=None):
    source=np.asarray(source,dtype=float)
    target=source.size if n_a is None else int(n_a)
    if n_a is not None and target!=n_a:
        raise ValueError("n_a must be an integer")
    grid=double_exponential_grid(float(source[0]),float(source[-1]),target)
    grid[0],grid[-1]=source[0],source[-1]
    if grid.size!=target or np.any(np.diff(grid)<=0):
        raise RuntimeError("Double-exponential asset grid is not strictly increasing")
    return grid


def beta_grid(beta_mean,beta_sd,n_beta=N_BETA,beta_max=None):
    psi=np.sqrt(n_beta-1.)
    grid=float(beta_mean)+float(beta_sd)*np.linspace(-psi,psi,n_beta)
    if beta_max is not None and grid.max()>=beta_max:
        raise ValueError(f"beta grid {grid.max():.6f} reaches the stability bound {beta_max:.6f}")
    return grid


def kv_income(work):
    process=Path(work)/INCOME_DIR/INCOME_FILE
    d=loadmat(process,squeeze_me=True,struct_as_record=False)["discmodel1"]
    P=np.asarray(d.yPtrans,dtype=float);P=P/P.sum(axis=1,keepdims=True)
    pz=np.asarray(d.yPdist,dtype=float).ravel();pz=pz/pz.sum()
    zlev=np.exp(np.asarray(d.logyPgrid,dtype=float).ravel())
    eps=np.asarray(d.logyTgrid,dtype=float).ravel()
    q=np.asarray(d.yTdist,dtype=float).ravel();q=q/q.sum()
    if eps.size!=5 or q.shape!=eps.shape:
        raise RuntimeError("Expected the five transitory atoms of the KV discretization")
    return process,dict(P=P,pz=pz,zlev=zlev,eps=eps,q=q)


@lru_cache(maxsize=2)
def _base_inputs(work_string, income_sha256):
    work=Path(work_string)
    process,income=kv_income(work)
    aftertax=(1-TAX_RATE)*1.
    kappa=1./((income["pz"]@income["zlev"])*(income["q"]@np.exp(income["eps"])))
    base=aftertax*kappa*income["zlev"][:,None]*np.exp(income["eps"])[None,:]
    source_a=source_asset_grid()
    sources=dict(kv_income=str(process))
    result=dict(**income,base=base,r=quarterly_rate(),transfer=TRANSFER,annual_gdp=ANNUAL_GDP,
                tax_rate=TAX_RATE,aftertax_income=aftertax,wN_aftertax=aftertax,
                income_parameter_source="all five KV Table A.2 estimated-arrivals parameters; fixed, not re-estimated",
                eis=EIS,delta=0.,zeta=0.,baseline_sigma=SIGMA,
                beta_weights=np.full(N_BETA,1./N_BETA),beta_transition=np.eye(N_BETA),
                source_a=source_a,pinned_a_points=np.array([ASSET_BOUNDARY_NODE,MPC_AMOUNT]),
                sources=sources,source_hashes={key:_file_hash(value) for key,value in sources.items()},
                grid_refinement="plain double-exponential grid with n_a points on the source range",
                beta_weight_convention="permanent discount-factor types with equal population shares",
                noise_convention="continuous log-normal added to unchanged five log-income atoms; mu=-sigma^2/2; mean income fixed",
                asset_snap=0.)
    for key in ARRAY_KEYS:
        if key in result and not np.isfinite(result[key]).all():
            raise RuntimeError(f"Nonfinite input {key}")
    if not np.isclose(income["q"].sum(),1,atol=1e-14):
        raise RuntimeError("Invalid transitory probabilities")
    return result


def model_inputs(work:Path,n_a=None):
    work=Path(work).resolve()
    income=ensure_kv_discretization(work)
    cached=_base_inputs(str(work),income["sha256"])
    result={k:(v.copy() if isinstance(v,np.ndarray) else (dict(v) if isinstance(v,dict) else v)) for k,v in cached.items()}
    result["a"]=refine_source_grid(result["source_a"],n_a)
    result["n_a"]=result["a"].size
    result["zlevels"]=result["zlev"].copy()
    return result


def baseline_calibration_path(work):
    return Path(work)/CALIBRATION_DIR/"baseline"/"calibration.json"


def fingerprint(result):
    h=hashlib.sha256(b"linear_noise_main_inputs_v2")
    for key in ARRAY_KEYS:
        h.update(key.encode());h.update(_array_hash(result[key]).encode())
    for key in ("r","transfer","annual_gdp","eis","delta","zeta","asset_snap"):
        h.update(f"{key}:{result[key]:.17g}".encode())
    return h.hexdigest()


def load_main_inputs(work:Path,n_a=None,calibration=None):
    work=Path(work).resolve()
    result=model_inputs(work,n_a)
    path=Path(calibration or os.environ.get("LINEAR_NOISE_CALIBRATION") or baseline_calibration_path(work))
    if not path.exists():
        raise FileNotFoundError(f"{path} is missing; run calibration.py --keys baseline")
    record=json.loads(path.read_text(encoding="utf-8"))
    beta=np.asarray(record["beta"],dtype=float)
    if beta.shape!=result["beta_weights"].shape or not np.all(np.diff(beta)>0):
        raise ValueError(f"Calibration {path} has an incompatible beta grid")
    result.update(beta=beta,beta_mean=float(record["beta_mean"]),beta_sd=float(record["beta_sd"]),
                  calibration="two-moment calibration on the linear-noise model",
                  calibration_source=str(path.resolve()))
    result["sources"]["calibration"]=str(path.resolve())
    result["source_hashes"]["calibration"]=_file_hash(path)
    result["fingerprint"]=fingerprint(result)
    saved=path.parent/f"sd{SIGMA:g}"/"model.npz"
    if saved.exists():
        with np.load(saved) as values:
            if values["c_pts"].shape[:2]==(beta.size,result["pz"].size) and np.allclose(values["beta"],beta,rtol=0,atol=0):
                warm=np.array([[np.interp(result["a"],values["a"],v) for v in block] for block in values["c_pts"]])
                if np.isfinite(warm).all() and warm.min()>0:
                    result["warm_c_pts"]=warm
                    result["warm_source"]="policy of the calibrated model"
    return result


def main():
    parser=argparse.ArgumentParser(description="Write results/input_audit.json")
    parser.add_argument("--work",type=Path,default=Path(__file__).resolve().parents[1])
    args=parser.parse_args()
    work=args.work.resolve();inputs=load_main_inputs(work)
    out=work/"results/input_audit.json";out.parent.mkdir(parents=True,exist_ok=True)
    audit={k:(v.tolist() if isinstance(v,np.ndarray) else v) for k,v in inputs.items()
           if k not in {"warm_c_pts","zlevels"}}
    audit["schema"]="main_inputs_v2"
    audit["refinement_checks"]={}
    for na in (400,800):
        fine=load_main_inputs(work,na)
        audit["refinement_checks"][str(na)]=dict(count=fine["a"].size,all_source_points_preserved=bool(np.isin(inputs["a"],fine["a"]).all()),fingerprint=fine["fingerprint"])
    out.write_text(json.dumps(audit,indent=2,allow_nan=False),encoding="utf-8")
    print(json.dumps({"audit":str(out),"beta":inputs["beta"].tolist(),"beta_weights":inputs["beta_weights"].tolist(),"n_a":inputs["n_a"],"fingerprint":inputs["fingerprint"]},indent=2),flush=True)


if __name__=="__main__":
    main()
