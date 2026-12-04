# Final check of the PE cases (residuals, monotone policy, masses, density check passed, same inputs), combines them, and writes `ACTIVE_RESULTS.json`.
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from model_setup import load_main_inputs
from run_pe_paper import BASELINE_LEVEL, combine
from validate_density import validated_current_sources

WORK=Path(__file__).resolve().parents[1]


def main():
    parser=argparse.ArgumentParser(description="")
    parser.add_argument("--n-a",type=int,default=800)
    parser.add_argument("--levels",nargs="+",type=float,default=(BASELINE_LEVEL,))
    args=parser.parse_args()
    levels=sorted(set(args.levels))
    parent=WORK/"results"
    root=parent/f"na{args.n_a}"
    inputs=load_main_inputs(WORK,n_a=args.n_a)
    node_counts=set()
    policy_shapes={}
    for sd in levels:
        case=root/f"sd{sd:g}"
        meta=json.loads((case/"metadata.json").read_text())
        model=json.loads((case/"model_metadata.json").read_text())
        node_counts.add(int(model["nodes"]))
        if (meta["n_a"]!=args.n_a or model["input_fingerprint"]!=inputs["fingerprint"]
                or meta["interpolation"]!="linear" or not meta["no_recalibration"]
                or not np.isclose(model["sigma"],sd,atol=1e-14,rtol=0)):
            raise RuntimeError(f"Incompatible case: {case}")
        if meta["policy_residual"]>1e-11 or meta["refined_quadrature_map_residual"]>5e-10:
            raise RuntimeError(f"Policy/quadrature check failed: {case}")
        if meta["distribution_residual"]>2e-11 or max(meta["best_relative_derivative_gaps"].values())>.005:
            raise RuntimeError(f"Distribution/derivative check failed: {case}")
        if not validated_current_sources(case,case/"density_checks.json"):
            raise RuntimeError(f"Missing or stale independent density validation: {case}")
        with np.load(case/"model.npz") as values:
            slopes=np.diff(values["c_pts"],axis=-1)/np.diff(values["x_pts"],axis=-1)
            if slopes.min()<-1e-10 or slopes.max()>1+1e-10:
                raise RuntimeError(f"Nonmonotone consumption or savings policy: {case}")
            if not np.allclose(values["D"].sum(axis=(1,2)),values["beta_weights"],atol=2e-11,rtol=0):
                raise RuntimeError(f"Permanent-type masses changed: {case}")
            policy_shapes[f"{sd:g}"]=dict(minimum_regular_slope=float(slopes.min()),maximum_regular_slope=float(slopes.max()))
    if len(node_counts)!=1:
        raise RuntimeError("Activate baseline and sensitivity on a common quadrature resolution")
    nodes=node_counts.pop()
    combine(root)
    files=["model_setup.py","calibration.py","integration.py","household_model.py",
           "policy_newton.py","recursion.py","recursion_higher.py",
           "run_pe_paper.py","finalize_pe_results.py","validate_density.py",
           "compute_constrained_share.py"]
    manifest=dict(n_a=args.n_a,results_root=str(root),noise_levels=levels,
        baseline_sigma=.005,baseline_case=str(root/"sd0.005"),
        baseline_reuses_same_case=True,interpolation="linear",nodes_per_interval=nodes,
        no_recalibration_across_sigma=True,calibration=inputs["calibration_source"],
        scope="PE household stationary distributions and one-time impact transfers",
        input_fingerprint=inputs["fingerprint"],input_sources=inputs["sources"],
        input_source_hashes=inputs["source_hashes"],
        code_sha256={str(WORK/"code"/name):hashlib.sha256((WORK/"code"/name).read_bytes()).hexdigest() for name in files},
        independent_density_validation=f"all {len(levels)} cases passed current-source 64/128-node checks",
        policy_shape_checks=policy_shapes,
        grid_refinement=str(parent/"grid_refinement/comparison.csv"))
    (parent/"ACTIVE_RESULTS.json").write_text(json.dumps(manifest,indent=2),encoding="utf-8")
    (parent/"README.txt").write_text(f"""PE baseline and noise sensitivity

Active results: na{args.n_a}; {args.n_a} asset points at every sigma.
Sigma grid: {', '.join(f'{sd:g}' for sd in levels)}.
Baseline: sd0.005, solved with the discount factors of calibration/baseline/calibration.json
(assets/annual GDP = 1, MPC out of $1,000 = .25 at sigma=.005). The other sigmas keep these
discount factors; each sigma has its own policy and stationary D.
Linear cash-on-hand interpolation, continuous normal-noise integration, {nodes} local
Gauss-Legendre nodes per policy interval, exact integrated Young lotteries.

Results and validation:
  coefficients.csv: derivatives and steady-state moments, by sigma.
  impact_responses.csv: exact nonlinear changes and full Taylor responses.
  constrained_share.csv: conditional normal-CDF integration, not node counting.
  sd*/derivative_checks.csv: level finite differences and C3 from dC2.
  sd*/density_checks.json: independent differentiated-density integrals, 64/128.
""",encoding="utf-8")
    print(json.dumps(dict(active_manifest=str(parent/"ACTIVE_RESULTS.json"),n_a=args.n_a,
        baseline=str(root/"sd0.005"),validated_noise_cases=len(levels),
        interpolation="linear"),indent=2))


if __name__=="__main__":main()
