# Higher-order approximation inputs (Figure E.6) and the finite-difference check by step size (Figure C.1).
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

WORK = Path(__file__).resolve().parents[1]
CASE = WORK/"results/na800/sd0.005"
SCENARIOS = WORK/"results/pe_data/scenarios"
KEYS = ("baseline", "repA1", "repA4", "stochbeta", "mort", "halftr", "ndl", "ars")
DATA = WORK/"results/paper_figdata"


def scenario_orders():
    written = []
    for key in KEYS:
        source = SCENARIOS/key/"responses.csv"
        metadata = SCENARIOS/key/"metadata.json"
        meta = json.loads(metadata.read_text(encoding="utf-8"))
        if int(meta["n_a"]) != 800 or not np.isclose(float(meta["sigma"]), 0.005):
            raise ValueError(f"Unexpected E.6 calibration for {key}")
        d = pd.read_csv(source)
        required = ["second_ratio_knot", "third_ratio_knot", "impact_nonlinear"]
        if not set(required).issubset(d.columns) or not np.isfinite(d[required].to_numpy()).all():
            raise ValueError(f"Missing/nonfinite saved exact-knot ratios for {key}")
        gdp = float(np.median(d.delta_model[d.shock_pct > 0]/d.shock_pct[d.shock_pct > 0]))*100
        d = d[d.shock_pct > 0].sort_values("shock_pct")
        nonlinear = d.impact_nonlinear*gdp/100
        out = pd.DataFrame(dict(size_pct=d.shock_pct/100, transfer0=d.delta_model,
                                C0_nl=nonlinear, C0_lin=d.impact_linear*gdp/100,
                                C0_2nd=d.second_ratio_knot*nonlinear,
                                C0_3rd=d.third_ratio_knot*nonlinear))
        path = DATA/"pe_smooth_scenarios"/key/"smooth_sd0.005_na800"/"responses_by_size.csv"
        path.parent.mkdir(parents=True, exist_ok=True)
        out.to_csv(path, index=False)
        provenance = dict(derivative_method="exact_knot", scenario=key, n_a=800, sigma=0.005,
                          source_ratios=["second_ratio_knot", "third_ratio_knot"],
                          source_csv=str(source.relative_to(WORK)),
                          source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
                          metadata_sha256=hashlib.sha256(metadata.read_bytes()).hexdigest(),
                          model_sha256=meta["model_sha256"], numerical_solves=False)
        (path.parent/"derivative_method.json").write_text(
            json.dumps(provenance, indent=2)+"\n", encoding="utf-8")
        written.append(path)
    return written


def fd_plateau(case=CASE):
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from household_model import NoiseModel
    model = NoiseModel.load(case)
    meta = json.loads((case/"metadata.json").read_text())
    C = {}
    def level(k, h):
        if (k, h) not in C:
            C[k, h] = model.impact(k*h)
        return C[k, h]
    rows = []
    for frac in (1e-5, 3e-5, 1e-4, 3e-4, 1e-3, 3e-3, 1e-2):
        h = frac*model.annual_gdp
        c0, cp, cm, c2p, c2m = level(0, 0.), level(1, h), level(-1, h), level(2, h), level(-2, h)
        d1, d2 = (cp-2*c0+cm)/h**2, (c2p-2*c0+c2m)/(2*h)**2
        rows.append(dict(object="C0", h_annual_gdp=frac, fd1=(cp-cm)/(2*h), fd2=d1, fd2_richardson=(4*d1-d2)/3,
                         fd3=(c2p-2*cp+2*cm-c2m)/(2*h**3), analytic1=meta["C1"],
                         analytic2=meta["C2"], analytic3=meta["C3"],
                         knot2=meta["C2_knot"], knot3=meta["C3_knot"]))
    df = pd.DataFrame(rows)
    path = DATA/"fd_plateau"/"derivatives_by_step.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)
    return path


def main():
    parser = argparse.ArgumentParser(description="", formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--skip-fd", action="store_true", help="skip the finite-difference data of Figure C.1 (about 1 minute)")
    parser.add_argument("--scenarios-only", action="store_true", help="export only exact-knot E.6 inputs")
    args = parser.parse_args()
    for path in scenario_orders():
        print(path)
    if not args.skip_fd and not args.scenarios_only:
        print(fd_plateau())


if __name__ == "__main__":
    main()
