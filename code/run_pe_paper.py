# Solves the 800-point PE model (baseline noise volatility 0.005; `--levels` for others), computes the nonlinear response and the 1st–3rd-order Taylor approximations by transfer size, the constrained share, and finite-difference checks of the derivatives.
from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_name,"1")

import numpy as np
import pandas as pd

from model_setup import load_main_inputs
from household_model import NoiseModel
from policy_newton import solve_policy_newton
from compute_constrained_share import ConstrainedShare

WORK = Path(__file__).resolve().parent.parent
BASELINE_LEVEL = .005
NOISE_LEVELS = (.001,.0025,.01,.02,.05)
LEVELS = tuple(sorted((BASELINE_LEVEL,)+NOISE_LEVELS))


def recursion_coefficients(model):
    from recursion_higher import NoiseHigher
    rec = NoiseHigher(model, nodes=model.nodes)
    convergence = rec.solve_all()
    return dict(**rec.aggregate(), convergence=convergence)


def case_outputs(model, case, higher_order="recursion"):
    started = time.perf_counter()
    case = Path(case)
    coeff = model.derivatives(0.)
    knot = dict(C2=coeff["C2"], C3=coeff["C3"])
    recursion = recursion_coefficients(model) if higher_order == "recursion" else None
    orders = dict(C2=recursion["C2"], C3=recursion["C3"]) if recursion else knot
    c0 = model.impact(0.)
    shock = np.unique(np.round(np.r_[np.linspace(0,1,26),np.linspace(0,10,41),.1,.25,.5,1,2,5,10],12))
    responses = []
    for x in shock:
        delta = model.annual_gdp * x / 100
        nonlinear = model.impact(delta)-c0 if delta else 0.
        first = coeff["C1"]*delta
        second = first+.5*orders["C2"]*delta**2
        third = second+orders["C3"]*delta**3/6
        second_knot = first+.5*knot["C2"]*delta**2
        third_knot = second_knot+knot["C3"]*delta**3/6
        scale = 100/model.annual_gdp
        responses.append(dict(sd_xi=model.sd,shock_pct=x,nonlinear=scale*nonlinear,
            linear=scale*first,second_order=scale*second,third_order=scale*third,
            second_order_knot=scale*second_knot,third_order_knot=scale*third_knot))
    pd.DataFrame(responses).to_csv(case/"impact_responses.csv",index=False)
    share_evaluator = ConstrainedShare(model)
    share_x = np.unique(np.round(np.r_[np.linspace(0,1,201),np.linspace(0,10,401),.1,.25,.5,1,5,10],12))
    shares = np.array([share_evaluator(model.annual_gdp*x/100) for x in share_x])
    if np.any(np.diff(shares)>2e-12) or shares.min() < -1e-12:
        raise RuntimeError("Constrained-share bounds or monotonicity failed")
    if abs(shares[0]-coeff["lambda"])>2e-11:
        raise RuntimeError("Independent CDF share and slope-integrator share disagree")
    pd.DataFrame(dict(sd_xi=model.sd,shock_pct=share_x,delta_model=model.annual_gdp*share_x/100,
        constrained_share=shares,constrained_share_pct=100*shares,
        change_pp=100*(shares-shares[0]))).to_csv(case/"constrained_share.csv",index=False)
    derivative_checks = []
    for h in (2e-6,5e-6,1e-5,2e-5,5e-5,1e-4):
        values = {j:model.impact(j*h) for j in (-2,-1,1,2)}
        fd1 = (values[-2]-8*values[-1]+8*values[1]-values[2])/(12*h)
        fd2 = (-values[2]+16*values[1]-30*c0+16*values[-1]-values[-2])/(12*h*h)
        fd3 = (model.derivatives(h, only_C2=True)["C2"]-model.derivatives(-h, only_C2=True)["C2"])/(2*h)
        fd3_level = (values[2]-2*values[1]+2*values[-1]-values[-2])/(2*h**3)
        derivative_checks.append(dict(h_model=h,C1_fd=fd1,C2_fd=fd2,C3_from_C2=fd3,C3_from_levels=fd3_level,
            relative_gap_C1=abs(fd1-coeff["C1"])/max(abs(coeff["C1"]),1e-12),
            relative_gap_C2=abs(fd2-coeff["C2"])/max(abs(coeff["C2"]),1e-12),
            relative_gap_C3=abs(fd3-coeff["C3"])/max(abs(coeff["C3"]),1e-12),
            relative_gap_C3_levels=abs(fd3_level-coeff["C3"])/max(abs(coeff["C3"]),1e-12)))
    pd.DataFrame(derivative_checks).to_csv(case/"derivative_checks.csv",index=False)
    best = {f"C{k}":min(row[f"relative_gap_C{k}"] for row in derivative_checks) for k in (1,2,3)}
    if max(best.values()) > .005:
        raise RuntimeError(f"Derivative checks failed: {best}")
    assets = float(np.sum(model.Dend*model.a))/model.support_mass
    mpc_amount = float(1000/((21.54e12/128.579e6)/4))
    mpc = (model.impact(mpc_amount)-c0)/mpc_amount
    summary = dict(sd_xi=model.sd,n_a=model.na,interpolation="linear",income_integration="continuous; every policy knot",
        C_ss=c0,A_ss=assets,assets_to_annual_gdp=assets/model.annual_gdp,mpc_1000=mpc,
        C1=coeff["C1"],C2=orders["C2"],C3=orders["C3"],lambda_zero=coeff["lambda"],
        higher_order_method=higher_order,C2_knot=knot["C2"],C3_knot=knot["C3"],
        C2_recursion=recursion["C2"] if recursion else None,C3_recursion=recursion["C3"] if recursion else None,
        recursion_max_residual=max(recursion["convergence"][k] for k in ("cx_residual","cxx_residual","cxxx_residual")) if recursion else None,
        best_relative_derivative_gaps=best,source_cache=str(case/"model.npz"),
        no_recalibration=True,policy_residual=model.diagnostics["policy"]["residual"],
        refined_quadrature_map_residual=model.diagnostics["quadrature"]["maximum_map_residual"],
        distribution_residual=model.diagnostics["distribution"]["residual"],
        baseline_is_sensitivity_row=bool(np.isclose(model.sd,.005)),
        seconds_outputs=time.perf_counter()-started)
    (case/"metadata.json").write_text(json.dumps(summary,indent=2,allow_nan=False),encoding="utf-8")
    (case/"all_knot_derivative_components.json").write_text(json.dumps(coeff,indent=2,allow_nan=False),encoding="utf-8")
    if recursion:
        (case/"recursion_derivatives.json").write_text(json.dumps(recursion,indent=2,allow_nan=False),encoding="utf-8")
    print(json.dumps(summary),flush=True)
    return summary


def combine(root):
    root = Path(root)
    summaries=[]
    for name in ("impact_responses","constrained_share"):
        files=sorted(root.glob(f"sd*/{name}.csv"))
        if files:
            pd.concat([pd.read_csv(p) for p in files],ignore_index=True).sort_values(["sd_xi","shock_pct"]).to_csv(root/f"{name}.csv",index=False)
    for p in root.glob("sd*/metadata.json"):
        summaries.append(json.loads(p.read_text(encoding="utf-8")))
    if summaries:
        flat=pd.DataFrame([{k:v for k,v in item.items() if not isinstance(v,(dict,list))} for item in summaries]).sort_values("sd_xi")
        flat.to_csv(root/"coefficients.csv",index=False)
        analytic=root/"analytical_derivatives";analytic.mkdir(exist_ok=True)
        flat.to_csv(analytic/"local_derivatives.csv",index=False)
    return summaries


def main():
    parser=argparse.ArgumentParser(description="")
    parser.add_argument("--levels",nargs="+",type=float,default=(BASELINE_LEVEL,))
    parser.add_argument("--n-a",type=int,default=800)
    parser.add_argument("--nodes",type=int,default=16)
    parser.add_argument("--out-dir",type=Path)
    parser.add_argument("--combine-only",action="store_true")
    parser.add_argument("--force",action="store_true")
    parser.add_argument("--outputs-only",action="store_true")
    parser.add_argument("--higher-order",choices=("recursion","knot"),default="recursion",
        help="C2, C3 for the second/third-order columns: Appendix-B recursion (default) or all-knot formula")
    parser.add_argument("--calibration",type=Path,
        help="calibration.json from calibration.py; default: the baseline calibration "
             "(also settable with LINEAR_NOISE_CALIBRATION). Use a new --out-dir: cached cases with other "
             "discount factors are refused.")
    args=parser.parse_args()
    inputs=load_main_inputs(WORK,n_a=args.n_a,calibration=args.calibration)
    root=args.out_dir or WORK/"results"/f"na{len(inputs['a'])}"
    root.mkdir(parents=True,exist_ok=True)
    if not args.combine_only:
        sequence=sorted(args.levels,key=lambda s:abs(np.log(s/.005)))
        previous=None
        for sigma in sequence:
            case=root/f"sd{sigma:g}";case.mkdir(exist_ok=True)
            if (case/"model_metadata.json").exists() and not args.force:
                saved=json.loads((case/"model_metadata.json").read_text())
                if (int(saved["na"])!=len(inputs["a"]) or
                    not np.isclose(saved["sigma"],sigma,rtol=0,atol=1e-14) or
                    saved.get("interpolation")!="linear" or
                    saved.get("input_fingerprint")!=inputs["fingerprint"]):
                    raise RuntimeError(f"Cached case has different inputs or resolution: {case}; choose a new output directory")
            if (case/"metadata.json").exists() and not args.force and not args.outputs_only:
                print(f"[PE] reuse completed {case}",flush=True);continue
            if (case/"model.npz").exists() and not args.force:
                model=NoiseModel.load(case)
            else:
                model=NoiseModel(inputs,sigma,nodes=args.nodes)
                warm=previous.c_pts if previous is not None else inputs.get("warm_c_pts")
                if warm is None:
                    model.solve_policy(tol=1e-2)
                    warm=model.c_pts
                solve_policy_newton(model,warm=warm)
                check=model.verify_quadrature()
                if check["maximum_map_residual"] > 5e-10:
                    model.nodes *= 2
                    solve_policy_newton(model,warm=model.c_pts)
                    check=model.verify_quadrature()
                    if check["maximum_map_residual"] > 5e-10:
                        raise RuntimeError("Euler quadrature needs more refinement")
                model.solve_distribution()
                model.save(case)
            case_outputs(model,case,higher_order=args.higher_order)
            previous=model
    summaries=combine(root)
    print(f"Completed {len(summaries)} cases in {root}",flush=True)


if __name__=="__main__":main()
