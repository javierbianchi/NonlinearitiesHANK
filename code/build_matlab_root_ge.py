# Same for the GE results.
import argparse
import shutil
from pathlib import Path

import numpy as np
import pandas as pd

from pipeline_layers import SELECTIONS, conversion_layers

WORK = Path(__file__).resolve().parents[1]
SRC = WORK/"results/paper_review/revised_results"
ROOT = WORK/"results/paper_matlab_root"


def convert(layers):
    for sub in ("outputs_ge_scenarios", "outputs_ge_other_shocks_final"):
        out = ROOT/"GE"/sub
        out.mkdir(parents=True, exist_ok=True)
        for path in (SRC/"GE"/sub).glob("*.csv"):
            shutil.copy2(path, out/path.name)
    if "appendix" not in layers:
        return
    new = pd.read_csv(SRC/"targeting_share_comparison/ge_targeting_share_comparison.csv")
    if not np.allclose(new.impact_y_lin, new.impact_c0_lin) or not np.allclose(new.impact_y_nl, new.impact_c0_nl):
        raise ValueError("Output and consumption responses differ; annual output cannot be taken from consumption")
    gdp = new.annual_output_model
    old = pd.DataFrame(dict(
        size_pct=new.size_pct, transfer0_progressive=new.transfer0_lin,
        impact_y0_lin=new.impact_y_lin, impact_y0_nl=new.impact_y_nl,
        impact_c0_lin=new.impact_c0_lin, impact_c0_nl=new.impact_c0_nl,
        impact_y0_share_annual_gdp_lin=new.impact_y_lin/gdp, impact_y0_share_annual_gdp_nl=new.impact_y_nl/gdp,
        annual_y4_lin=new.annual_c4_lin, annual_y4_nl=new.annual_c4_nl,
        annual_y4_share_annual_gdp_lin=new.annual_c4_lin/gdp, annual_y4_share_annual_gdp_nl=new.annual_c4_nl/gdp,
        recipient_share=new.recipient_share, recipient_share_pct=new.recipient_share_pct,
        recipient_mass=new.recipient_share, recipient_cutoff_income=new.income_cutoff))
    old = old.sort_values(["recipient_share", "size_pct"])
    out = ROOT/"targeting_share_comparison"
    out.mkdir(parents=True, exist_ok=True)
    old.to_csv(out/"ge_targeting_share_comparison.csv", index=False)
    for share, group in old.groupby("recipient_share"):
        row = group.iloc[(group.size_pct-.1).abs().argmin()]
        print(f"recipient share {share:g}: {len(group)} sizes; L/NL at {100*row.size_pct:g}% = "
              f"{row.impact_y0_lin/row.impact_y0_nl:.4f}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--layer", choices=SELECTIONS, default="all",
                        help="convert the results of the layers up to this one (default: all)")
    convert(conversion_layers(parser.parse_args().layer, WORK))


if __name__ == "__main__":
    main()
