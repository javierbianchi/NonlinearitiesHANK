# Data for Figure C.2(c, d): L/N on the 640-, 800- and 960-point grids, PE and GE.
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.dont_write_bytecode = True
import pandas as pd

WORK = Path(__file__).resolve().parents[2]
LN = WORK / "results"
OUT = WORK / "results_numerical_robustness"
FIG = OUT / "figdata"
GE_SUMMARY = "GE/outputs_ge_scenarios/ge1_baseline__experiment_summary.csv"


def pe_ratio(path):
    d = pd.read_csv(path)
    d = d[d.shock_pct > 0]
    return pd.Series((d.linear / d.nonlinear).to_numpy(), index=d.shock_pct.round(10).to_numpy())


def ge_frame(path):
    d = pd.read_csv(path).sort_values("size_pct")
    return d.set_index((100 * d.size_pct).round(10))


def main():
    FIG.mkdir(parents=True, exist_ok=True)
    summary = {}

    pe = {800: pe_ratio(LN / "na800/sd0.005/impact_responses.csv")}
    for n in (640, 960):
        p = OUT / f"pe/na{n}/sd0.005/impact_responses.csv"
        if p.exists():
            pe[n] = pe_ratio(p)
    grid_pe = pd.DataFrame({f"r{n}": s for n, s in sorted(pe.items())})
    grid_pe.index.name = "x"
    grid_pe.reset_index().to_csv(FIG / "grid_pe.csv", index=False)
    summary["pe_grid_max_abs_gap_vs_800"] = {
        n: float((grid_pe[f"r{n}"] - grid_pe["r800"]).abs().max()) for n in pe if n != 800}
    summary["pe_grid_lnl_at_1pct"] = {n: float(grid_pe.loc[1.0, f"r{n}"]) for n in pe}
    summary["pe_grid_lnl_at_10pct"] = {n: float(grid_pe.loc[10.0, f"r{n}"]) for n in pe}
    for n in pe:
        meta = (LN / "na800/sd0.005/metadata.json") if n == 800 else (OUT / f"pe/na{n}/sd0.005/metadata.json")
        if meta.exists():
            m = json.loads(meta.read_text())
            summary.setdefault("pe_grid_A_C1", {})[n] = dict(A_ss=m["A_ss"], C1=m["C1"], C2=m["C2"], C3=m["C3"])

    ge = {800: ge_frame(LN / "paper_review/revised_results" / GE_SUMMARY)}
    for n in (640, 960):
        p = OUT / f"ge/na{n}" / GE_SUMMARY
        if p.exists():
            ge[n] = ge_frame(p)
    grid_ge = pd.DataFrame({f"r{n}": d.impact_c0_lin / d.impact_c0_nl for n, d in sorted(ge.items())})
    grid_ge.index.name = "x"
    grid_ge.reset_index().to_csv(FIG / "grid_ge.csv", index=False)
    summary["ge_grid_max_abs_gap_vs_800"] = {
        n: float((grid_ge[f"r{n}"] - grid_ge["r800"]).abs().max()) for n in ge if n != 800}
    summary["ge_grid_lnl_at_1pct"] = {n: float(grid_ge.loc[1.0, f"r{n}"]) for n in ge}
    summary["ge_grid_lnl_at_10pct"] = {n: float(grid_ge.loc[10.0, f"r{n}"]) for n in ge}
    summary["ge_grid_max_residual"] = {n: float(d.maximum_target_residual.max()) for n, d in ge.items()}

    (OUT / "figdata" / "summary.json").write_text(json.dumps(summary, indent=2, default=str))
    print(json.dumps(summary, indent=1, default=str))


if __name__ == "__main__":
    main()
