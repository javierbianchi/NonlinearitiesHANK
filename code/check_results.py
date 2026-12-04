# Compares the baseline's key numbers (assets/GDP, MPC, C1–C3, L/N in PE and GE at 1%, 5% and 10%) with `inputs/reference_results.json`; run after layer 1. `--write-reference` rewrites the reference file.
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

WORK = Path(__file__).resolve().parents[1]
REFERENCE = WORK/"inputs/reference_results.json"
CASE = WORK/"results/na800/sd0.005"
GE = WORK/"results/paper_review/revised_results/GE/outputs_ge_scenarios/ge1_baseline__experiment_summary.csv"
SIZES = (1., 5., 10.)


def current():
    meta = json.loads((CASE/"metadata.json").read_text(encoding="utf-8"))
    values = {k: float(meta[k]) for k in ("assets_to_annual_gdp", "mpc_1000", "C1", "C2", "C3")}
    pe = pd.read_csv(CASE/"impact_responses.csv")
    ge = pd.read_csv(GE)
    for x in SIZES:
        row = pe.loc[(pe.shock_pct-x).abs() < 1e-9].iloc[0]
        values[f"PE L/N at {x:g}%"] = float(row.linear/row.nonlinear)
        row = ge.loc[(ge.x_pct-x).abs() < 1e-9].iloc[0]
        values[f"GE L/N at {x:g}%"] = float(row.impact_c0_lin/row.impact_c0_nl)
    return values


def main():
    parser = argparse.ArgumentParser(description="Compare the baseline results (layer 1) with the reference values")
    parser.add_argument("--rtol", type=float, default=1e-6)
    parser.add_argument("--write-reference", action="store_true")
    args = parser.parse_args()
    values = current()
    if args.write_reference:
        REFERENCE.write_text(json.dumps(values, indent=2)+"\n", encoding="utf-8")
        print(f"Wrote {REFERENCE}")
        return
    reference = json.loads(REFERENCE.read_text(encoding="utf-8"))
    failed = []
    print(f"{'':20s}{'this run':>16s}{'reference':>16s}{'rel. gap':>11s}")
    for name, ref in reference.items():
        gap = abs(values[name]-ref)/max(abs(ref), 1e-12)
        print(f"{name:20s}{values[name]:16.8g}{ref:16.8g}{gap:11.1e}")
        if gap > args.rtol:
            failed.append(name)
    if failed:
        sys.exit(f"Differ from the reference by more than {args.rtol:g}: {', '.join(failed)}")
    print(f"All {len(reference)} values match the reference (relative gap below {args.rtol:g}).")


if __name__ == "__main__":
    main()
