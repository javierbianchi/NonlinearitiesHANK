# Exports the other-shocks results (monetary, TFP, β, labor tax) for the figures.
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

WORK = Path(__file__).resolve().parents[1]
RUNS = WORK/'results/across_shocks'
OUT = WORK/'results/paper_matlab_root/GE/outputs_ge_other_shocks_final'


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    model = json.loads((WORK/'results/na800/sd0.005/model_metadata.json').read_text())
    annual_gdp = 4.0
    transfer = float(model['transfer'])
    a = pd.read_csv(RUNS/'anticipated_ge_grid/summary.csv').sort_values('delta')
    anticipated = pd.DataFrame(dict(
        scenario='ge1_baseline', kind='anticipated_transfer', size_pct=a.delta/annual_gdp,
        delta_model=a.delta, impact_y_lin=a.linear_output_impact, impact_y_nl=a.nonlinear_output_impact,
        transfer_ss=transfer, annual_output_model=annual_gdp,
        maximum_target_residual=a.maximum_target_residual,
        source_case=[str(RUNS/'anticipated_ge_grid'/f'fraction_{f:.12g}') for f in a.shock_fraction_mean_income]))
    path = OUT/'final_anticipated_hank_pos.csv'
    anticipated.to_csv(path, index=False)
    print(path)
    print(anticipated[['size_pct', 'impact_y_lin', 'impact_y_nl']].to_string(index=False))


if __name__ == '__main__':
    main()
