# Calibrates the discount factors (and χ for labor supply) to the targets (assets/GDP = 1, MPC out of $1,000 = 0.25), for the baseline and each scenario.
from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_name, "1")

import numpy as np

from model_setup import (CALIBRATION_DIR, MPC_AMOUNT, SIGMA, baseline_calibration_path,
                                 beta_grid, beta_upper_bound, model_inputs)

WORK = Path(__file__).resolve().parents[1]
TARGET_ASSETS, TARGET_MPC, TARGET_OUTPUT = 1.0, 0.25, 1.0
TOLERANCE = 1e-8
KEYS = ("baseline", "repA1", "repA4", "stochbeta", "mort", "halftr", "ndl", "ars", "labor")
START = dict(baseline=(0.9760594038406765, 0.008049788819737537),
             repA1=(0.9874050684846533,),
             repA4=(0.9922453113735095,),
             stochbeta=(0.9831340272213599, 0.02889259130823747),
             mort=(0.9815250595520716, 0.008449311304306144),
             halftr=(0.9705203330284489, 0.01073936792153354),
             ndl=(0.9625687199067874, 0.014556103635854328),
             ars=(0.9759667540901347, 0.005778595592882684),
             labor=(0.9643483789791188, 0.008628746951360254, 1.1318707810011017))


def moments(model):
    assets = float(np.sum(model.Dend*model.a))/model.support_mass
    c0 = model.impact(0.)
    mpc = (model.impact(MPC_AMOUNT)-c0)/MPC_AMOUNT
    out = dict(assets=assets, assets_to_annual_gdp=assets/model.annual_gdp, mpc_1000=float(mpc))
    if getattr(model, "labor", False):
        out["output"] = float(model.Y_ss)
    return out


def targets_of(key):
    if key in ("repA1", "repA4"):
        return dict(assets_to_annual_gdp=float(key[-1]))
    out = dict(assets_to_annual_gdp=TARGET_ASSETS, mpc_1000=TARGET_MPC)
    if key == "labor":
        out["output"] = TARGET_OUTPUT
    return out


def calibrate(build, theta0, targets, *, tol=TOLERANCE, max_iter=40, log=print):
    names = list(targets)
    history, state = [], {"warm": None}

    def evaluate(theta):
        started = time.perf_counter()
        model = build(np.asarray(theta, float), state["warm"])
        state["warm"] = model.c_pts.copy()
        mom = moments(model)
        gaps = np.array([mom[n]-targets[n] for n in names])
        history.append(dict(theta=[float(t) for t in theta], **mom, gaps=gaps.tolist(),
                            seconds=time.perf_counter()-started))
        log(f"[calibration] theta={np.array2string(np.asarray(theta), precision=10)} "
            + " ".join(f"{n}={mom[n]:.10f}" for n in names) + f"  max|gap|={np.max(np.abs(gaps)):.2e}", flush=True)
        return model, mom, gaps

    theta = np.asarray(theta0, float)
    model, mom, gaps = evaluate(theta)
    if np.max(np.abs(gaps)) < tol:
        return dict(theta=theta, model=model, moments=mom, gaps=gaps, history=history,
                    iterations=0, converged=True)
    jac = np.empty((len(names), len(theta)))
    for k in range(len(theta)):
        probe = theta.copy(); probe[k] += 2e-5
        _, _, g = evaluate(probe)
        jac[:, k] = (g-gaps)/2e-5
    for iteration in range(max_iter):
        if np.max(np.abs(gaps)) < tol:
            return dict(theta=theta, model=model, moments=mom, gaps=gaps, history=history,
                        iterations=iteration, converged=True)
        step = -np.linalg.solve(jac, gaps)
        accepted = False
        for power in range(10):
            trial = theta+.5**power*step
            if len(trial) > 1 and trial[1] <= 0:
                continue
            try:
                t_model, t_mom, t_gaps = evaluate(trial)
            except (ValueError, RuntimeError) as err:
                log(f"[calibration] step too long, halving it ({err})", flush=True)
                continue
            if np.linalg.norm(t_gaps) < np.linalg.norm(gaps):
                s, y = trial-theta, t_gaps-gaps
                jac += np.outer(y-jac@s, s)/float(s@s)
                theta, model, mom, gaps, accepted = trial, t_model, t_mom, t_gaps, True
                break
        if not accepted:
            raise RuntimeError(f"Calibration line search failed at gaps {gaps}")
    raise RuntimeError(f"Calibration did not converge in {max_iter} iterations: gaps {gaps}")


def baseline_builder(n_a, sigma=SIGMA, nodes=16):
    from household_model import NoiseModel
    from policy_newton import solve_policy_newton
    inputs = model_inputs(WORK, n_a=n_a)
    beta_max = beta_upper_bound(inputs["r"])

    def build(theta, warm):
        local = dict(inputs)
        local["beta"] = beta_grid(theta[0], theta[1], len(inputs["beta_weights"]), beta_max)
        local["calibration"] = "two-moment calibration on the linear-noise model"
        model = NoiseModel(local, sigma, nodes=nodes)
        if warm is None:
            model.solve_policy(tol=1e-2)
            warm = model.c_pts
        solve_policy_newton(model, warm=warm, verbose=False)
        model.solve_distribution()
        return model
    return build


def scenario_builder(key, n_a, sigma=SIGMA, nodes=16):
    from scenarios import ScenarioModel, load_scenario_inputs, scenario_record, warm_from_main

    def build(theta, warm):
        inputs = load_scenario_inputs(WORK, key, n_a, record=scenario_record(WORK, key, theta))
        model = ScenarioModel(inputs, sigma, nodes)
        if warm is None:
            warm = warm_from_main(model, WORK/CALIBRATION_DIR/"baseline"/f"sd{sigma:g}")
        model.solve_policy(warm=warm, verbose=False)
        model.solve_distribution()
        return model
    return build


def calibrate_key(key, n_a, tol):
    out = WORK/CALIBRATION_DIR/key
    targets = targets_of(key)
    print(json.dumps(dict(key=key, start=START[key], targets=targets, tol=tol, n_a=n_a, sigma=SIGMA,
                          mpc_amount_model=MPC_AMOUNT)), flush=True)
    build = baseline_builder(n_a) if key == "baseline" else scenario_builder(key, n_a)
    result = calibrate(build, START[key], targets, tol=tol)
    theta = result["theta"]
    common = dict(targets=targets, moments=result["moments"], gaps=[float(g) for g in result["gaps"]],
                  converged=bool(result["converged"]), iterations=int(result["iterations"]),
                  n_a=int(n_a), sigma=SIGMA, nodes=16, mpc_amount_model=MPC_AMOUNT, tolerance=tol,
                  history=result["history"])
    out.mkdir(parents=True, exist_ok=True)
    if key == "baseline":
        record = dict(description="baseline two-moment calibration on the linear-noise model",
                      beta_mean=float(theta[0]), beta_sd=float(theta[1]),
                      beta=beta_grid(theta[0], theta[1]).tolist(), beta_weights=[.2]*5, **common)
        path = baseline_calibration_path(WORK)
        path.write_text(json.dumps(record, indent=2, allow_nan=False))
    else:
        from scenarios import scenario_record
        record = dict(scenario_record(WORK, key, theta), **common)
        path = out/"calibration.json"
        path.write_text(json.dumps(record, indent=2, allow_nan=False))
    result["model"].save(out/f"sd{SIGMA:g}")
    print(f"[calibration] {key}: theta={theta.tolist()} moments={result['moments']} -> {path}", flush=True)
    return record


def collect_scenarios():
    records = {}
    for key in KEYS[1:]:
        path = WORK/CALIBRATION_DIR/key/"calibration.json"
        if path.exists():
            records[key] = {k: v for k, v in json.loads(path.read_text()).items() if k != "history"}
    (WORK/CALIBRATION_DIR/"scenario_calibrations.json").write_text(json.dumps(records, indent=2, allow_nan=False))
    return records


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--keys", nargs="+", choices=KEYS, default=list(KEYS))
    parser.add_argument("--n-a", type=int, default=800)
    parser.add_argument("--tol", type=float, default=TOLERANCE, help="max |moment gap|")
    parser.add_argument("--jobs", type=int, default=1, help="scenarios calibrated in parallel processes")
    parser.add_argument("--force", action="store_true", help="recalibrate keys that already have a calibration")
    parser.add_argument("--no-collect", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    todo = []
    for key in args.keys:
        done = baseline_calibration_path(WORK) if key == "baseline" else WORK/CALIBRATION_DIR/key/"calibration.json"
        if done.exists() and not args.force:
            saved = json.loads(done.read_text())
            if saved.get("converged") and saved.get("n_a") == args.n_a and saved.get("tolerance", 1) <= args.tol:
                print(f"[calibration] reuse {done}", flush=True)
                continue
        todo.append(key)
    if "baseline" in todo:
        calibrate_key("baseline", args.n_a, args.tol)
        todo.remove("baseline")
    if todo and not baseline_calibration_path(WORK).exists():
        raise RuntimeError("Calibrate the baseline first: its policy starts every scenario search")
    if args.jobs > 1 and len(todo) > 1:
        import subprocess
        import sys
        from concurrent.futures import ThreadPoolExecutor

        def launch(key):
            log = WORK/CALIBRATION_DIR/f"{key}.log"
            log.parent.mkdir(parents=True, exist_ok=True)
            command = [sys.executable, str(Path(__file__).resolve()), "--keys", key, "--n-a", str(args.n_a),
                       "--tol", str(args.tol), "--no-collect"] + (["--force"] if args.force else [])
            with log.open("w") as stream:
                status = subprocess.call(command, stdout=stream, stderr=subprocess.STDOUT)
            print(f"[calibration] {key}: exit {status} (log {log})", flush=True)
            return status
        with ThreadPoolExecutor(args.jobs) as pool:
            failed = [key for key, status in zip(todo, pool.map(launch, todo)) if status]
        if failed:
            raise RuntimeError(f"Calibration failed for {failed}")
    else:
        for key in todo:
            calibrate_key(key, args.n_a, args.tol)
    if args.no_collect:
        return
    records = collect_scenarios()
    print(json.dumps({k: dict(theta=[v["beta_mean"], v["beta_sd"]] + ([v["chi"]] if "chi" in v else []),
                              moments=v["moments"]) for k, v in records.items()}, indent=1), flush=True)


if __name__ == "__main__":
    main()
