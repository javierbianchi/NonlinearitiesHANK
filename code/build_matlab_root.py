# Puts the PE results in the folder layout the MATLAB figure code reads.
from __future__ import annotations

import argparse
import hashlib
import json
import os
import time
from multiprocessing import Pool
from pathlib import Path

for _key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_key, "1")

import numpy as np
import pandas as pd

from household_model import NoiseModel
from pipeline_layers import LAYERS, SELECTIONS, conversion_layers
from integration import TRUNC, _policy_coefficients, _eval_policy
from export_pe_paper_figures import group_levels, cash_cdf

WORK = Path(__file__).resolve().parents[1]
CASE = WORK / "results/na800/sd0.005"
REVIEW = WORK / "results/pe_data"
REVISED_TARGETING = WORK / "results/paper_review/revised_results/targeting_share_comparison"
ARRIVALS = WORK / "results/paper_review/arrivals/lambda_lnl_grid.csv"
OUT = WORK / "results/paper_matlab_root"
PE_MAIN = OUT / "PE/outputs_pe_main"
PE_SCEN = OUT / "PE/outputs_pe_scenarios"
PE_E250 = OUT / "PE/lambda_sweep/income_estarr_h237_e250_noise0"
TARGET = OUT / "targeting_share_comparison"
ARR_OUT = OUT / "reports/estimated_arrivals"

GDP_USD = 21.54e12 / 128.579e6
USD_PER_UNIT = GDP_USD / 4.0
COH_BIN_USD, COH_MAX_USD = 500.0, 400000.0

SCENARIOS = {
    "scen0_baseline": "baseline", "scen1_repA1": "repA1", "scen2_repA4": "repA4",
    "scen6_rho99": "stochbeta", "scen7_mort": "mort", "scen8_halftr": "halftr",
    "scen9_ndl": "ndl", "scen10_labor": "labor", "scen11_KV": "ars",
}
COH_SERIES = ((1, "median", .50), (2, "top25", .75), (3, "bottom25", .25),
              (4, "bottom10", .10), (5, "top10", .90))

REQUIRED = {
    "PE/outputs_pe_main/figure1a_coh_mpc_panel_data.csv": ["series", "coh", "mpc", "constrained"],
    "PE/outputs_pe_main/figure1a_coh_distribution.csv": ["bin_lo", "mass_median_beta"],
    "PE/outputs_pe_main/mpc_hist_marginal_bins.csv": ["bin_left", "bin_right", "share"],
    "PE/outputs_pe_main/figure1a_wealth_mpc_panel_data.csv": ["asset", "wealth_distribution", "low_income_consumption"],
    "PE/outputs_pe_main/transfer_K_U_total_resolved_consumption_AD.csv": ["size_pct", "total_nonlinear", "total_resolved_AD_first"],
    "PE/outputs_pe_main/transfer_experiment_summary.csv": ["size_pct", "annual_gdp_model"],
    "PE/outputs_pe_main/transfer_second_order_share_approx.csv": ["shock_pct", "constrained_share", "impact_nonlinear",
        "impact_linear_ad2nd", "impact_hybrid", "impact_seminonlinear"],
    **{f"PE/outputs_pe_scenarios/{name}_experiment_summary.csv": ["size_pct", "impact_c0_lin", "impact_c0_nl",
        "year_avg_pct_lin", "year_avg_pct_nl"] for name in SCENARIOS},
    "PE/lambda_sweep/income_estarr_h237_e250_noise0/transfer_experiment_summary.csv": ["size_pct", "impact_c0_lin",
        "impact_c0_nl", "year_avg_pct_lin", "year_avg_pct_nl"],
    "targeting_share_comparison/pe_targeting_share_comparison.csv": ["size_pct", "recipient_share",
        "impact_c0_share_annual_gdp_lin", "impact_c0_share_annual_gdp_nl"],
    "targeting_share_comparison/targeting_lnl_by_recipient_share.csv": ["recipient_share_pct", "pe_lnl_10", "ge_lnl_10"],
    "reports/estimated_arrivals/lambda_lnl_grid.csv": ["calibrated", "sweep", "lambda_epsilon", "lambda_eta",
        "constrained_share_pct", "lnl_1pct"],
}

UNPRODUCIBLE = [
    dict(file="PE/outputs_pe_main/mpc_hist_thousand_bins.csv",
         reason="Histogram of the $1,000 (secant) MPC is not in the revised data. Not read by the listed "
                "functions: Figure_1b takes the $1,000 mean from mpc_marginal_vs_1k_summary.json (revised "
                "metadata mpc_1000). Needed only by fig_mpc_hist_variants.",
         needed="integrate (c(x+$1000)-c(x))/$1000 over the continuous noise per (b,z,a,atom) and bin it; "
                "integration only, no solve."),
    dict(file="PE/outputs_pe_main/transfer_experiment_summary.csv: impact_c0_2nd/3rd and other higher-order columns",
         reason="Higher-order figures are revised separately, and the review data hold two C2/C3 versions "
                "(recursion and all-knot), so they are left out on purpose."),
    dict(file="PE/outputs_pe_main/transfer_second_order_share_approx.csv: impact_secondorder_*/impact_thirdorder_new",
         reason="Same as above (fig_pe_orders_* is not in scope)."),
    dict(file="PE/outputs_pe_main/figure1a_wealth_mpc_panel_data.csv: average_mpc, average_income_*, *_fd",
         reason="Read only by Figure_1a (asset-axis version) and fig_pe_mpc_profile_noise_compare, which are not "
                "in the list; average_mpc would need the noise-integrated local MPC by asset node."),
    dict(file="targeting_share_comparison/pe_targeting_share_comparison.csv: annual_c4_* columns",
         reason="The revised targeting run is impact-only (T=1). Not read by fig_targeting_pe_*."),
    dict(file="targeting_share_comparison/targeting_lnl_by_recipient_share.csv: *_05 columns (0.5% transfer)",
         reason="The revised recipient-share run has only the 1% transfer. Read only by "
                "fig_targeting_lnl_by_share(...,'05') (targeting_lnl_by_share_0p5pct), which the paper does not use."),
    dict(file="reports/estimated_arrivals/lambda_lnl_grid.csv: mpc_1000, ge_lnl_0p5pct, ge_lnl_1pct",
         reason="The revised arrival grid has no $1,000 MPC (its mpc_1000 column is the old calibration "
                "value) and no GE ratios (GE handled separately); without ge_lnl_1pct the function draws "
                "only the four PE panels, which are the ones the paper uses."),
]

_MODEL = None
_WEIGHTS = None


def required_layer(rel):
    if "outputs_pe_scenarios" in rel or "lambda_sweep" in rel or "estimated_arrivals" in rel:
        return "scenarios"
    if rel.endswith("targeting_lnl_by_recipient_share.csv"):
        return "targeting_share"
    return "baseline"


def required_files(layers):
    return {rel: cols for rel, cols in REQUIRED.items() if required_layer(rel) in layers}


def _init_worker():
    global _MODEL, _WEIGHTS
    _MODEL = NoiseModel.load(CASE)
    _WEIGHTS = coh_weights(_MODEL)


def _group_task(delta):
    return group_levels(_MODEL, float(delta))


def _cdf_task(args):
    which, cash = args
    return cash_cdf(_MODEL, _WEIGHTS[which], float(cash))


def median_beta_index(m):
    return int(np.searchsorted(np.cumsum(m.beta_weights), .5))


def coh_weights(m):
    b = median_beta_index(m)
    median = np.zeros_like(m.D)
    median[b] = m.D[b] / m.D[b].sum()
    return {"median_beta": median, "all": m.D / m.D.sum()}


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_csv(df, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)
    return path


def summary_from_scenario(key):
    r = pd.read_csv(REVIEW / "scenarios" / key / "responses.csv")
    meta = json.loads((REVIEW / "scenarios" / key / "metadata.json").read_text())
    c_ss = float(meta["C_ss"])
    r = r[r.shock_pct > 0].reset_index(drop=True)
    gdp = r.delta_model / (r.shock_pct / 100)
    if np.ptp(gdp) > 1e-12:
        raise RuntimeError(f"{key}: annual GDP not constant across shocks")
    gdp = float(gdp.iloc[0])
    out = pd.DataFrame(dict(size_pct=r.shock_pct / 100, transfer0=r.delta_model))
    for tag, imp, ann in (("lin", "impact_linear", "annual_linear_pct"), ("nl", "impact_nonlinear", "annual_nonlinear_pct")):
        out[f"impact_c0_{tag}"] = r[imp] * gdp / 100
        out[f"impact_mpc_{tag}"] = out[f"impact_c0_{tag}"] / out.transfer0
        out[f"annual_c_{tag}"] = r[ann] / 100 * c_ss * 4
        out[f"annual_mpc_{tag}"] = out[f"annual_c_{tag}"] / out.transfer0
        out[f"year_avg_pct_{tag}"] = r[ann]
    out["annual_gdp_model"] = gdp
    for tag in ("lin", "nl"):
        out[f"impact_c0_share_annual_gdp_{tag}"] = out[f"impact_c0_{tag}"] / gdp
        out[f"annual_c_share_annual_gdp_{tag}"] = out[f"annual_c_{tag}"] / gdp
    src = REVIEW / "scenarios" / key / "responses.csv"
    return out, dict(source=str(src), source_sha256=sha(src), C_ss=c_ss, annual_gdp_model=gdp,
                     scenario_model_case=meta.get("model_case"))


def build_decomposition(m, meta, pool):
    shares = pd.read_csv(REVIEW / "baseline_constrained_share.csv")
    review = pd.read_csv(REVIEW / "decomposition.csv")
    canon = pd.read_csv(REVIEW / "baseline_responses.csv")
    grid = shares.shock_pct.to_numpy()
    if not np.all(np.isin(np.round(review.shock_pct, 10), np.round(grid, 10))):
        raise RuntimeError("Review decomposition shocks are not on the constrained-share grid")
    deltas = m.annual_gdp * grid / 100
    started = time.perf_counter()
    levels = pool.map(_group_task, deltas, chunksize=4)
    print(f"[decomposition] {len(grid)} transfer sizes in {time.perf_counter()-started:.1f}s", flush=True)
    con0, unc0 = levels[int(np.flatnonzero(grid == 0)[0])]
    con = np.array([v[0] for v in levels]) - con0
    unc = np.array([v[1] for v in levels]) - unc0
    C1, lam0 = float(meta["C1"]), float(meta["lambda_zero"])
    d = pd.DataFrame(dict(shock_pct=grid, delta=deltas, dcon=con, dunc=unc,
                          linear=C1 * deltas, nonlinear=con + unc,
                          seminonlinear=lam0 * deltas + unc, hybrid=con + (C1 - lam0) * deltas,
                          constrained_share=shares.constrained_share.to_numpy()))
    merged = review.merge(d, on="shock_pct", suffixes=("_review", ""))
    gaps = {c: float(np.max(np.abs(merged[c] - merged[f"{c}_review"])))
            for c in ("linear", "nonlinear", "seminonlinear", "hybrid")}
    can = canon.merge(d, on="shock_pct", suffixes=("_canon", ""))
    gaps["nonlinear_vs_canonical_pct_gdp"] = float(np.max(np.abs(100 / m.annual_gdp * can.nonlinear - can.nonlinear_canon)))
    if max(gaps.values()) > 1e-9:
        raise RuntimeError(f"Decomposition does not reproduce review data: {gaps}")
    return d, dict(grid_points=len(grid), review_points=len(review), max_abs_gap_vs_review=gaps,
                   C1=C1, lambda_zero=lam0)


def build_coh(m, pool):
    b = median_beta_index(m)
    cum = np.cumsum(m.pz)
    rows, series_meta = [], []
    for code, name, q in COH_SERIES:
        z = int(np.searchsorted(cum, q, side="left"))
        xp, cp = m.x_pts[b, z], m.c_pts[b, z]
        x_star = float(xp[0])
        atoms = m.base[z][m.q > 0]
        x_lo = float(m.transfer + atoms.min() * np.exp(m.mu - TRUNC * m.sd))
        if x_lo < x_star:
            rows += [(code, z, x_lo, 1., x_lo, 1), (code, z, x_star, 1., x_star, 1)]
        slopes = np.diff(cp) / np.diff(xp)
        rows += [(code, z, float(x), float(s), float(c), 0) for x, s, c in zip(xp[:-1], slopes, cp[:-1])]
        series_meta.append(dict(series=code, label=name, percentile=q, perm_idx=z, beta_idx=b,
                                beta=float(m.beta[b]), coh_min_model=x_lo, coh_kink_model=x_star))
    panel = pd.DataFrame(rows, columns=["series", "perm_idx", "coh", "mpc", "consumption", "constrained"])
    edges_usd = np.arange(0., COH_MAX_USD + COH_BIN_USD, COH_BIN_USD)
    edges = edges_usd / USD_PER_UNIT
    started = time.perf_counter()
    dist = pd.DataFrame(dict(bin_lo=edges, bin_hi=np.append(edges[1:], np.inf)))
    for which in ("median_beta", "all"):
        cdf = np.array(pool.map(_cdf_task, [(which, x) for x in edges], chunksize=16))
        dist[f"mass_{which}"] = np.append(np.diff(cdf), 1. - cdf[-1])
    print(f"[cash distribution] {len(edges)} edges x 2 in {time.perf_counter()-started:.1f}s", flush=True)
    review = pd.read_csv(REVIEW / "cash_distribution.csv")
    agg = dist.groupby(np.floor(np.round(edges_usd) / 5000.).astype(int)).mass_median_beta.sum()
    gap = float(np.max(np.abs(agg.loc[(review.dollar_left // 5000).astype(int)].to_numpy() - review.mass.to_numpy())))
    tail = float(dist.mass_median_beta[edges_usd >= 125000].sum())
    review_tail = json.loads((REVIEW / "cash_distribution_metadata.json").read_text())["tail_over125k"]
    if gap > 1e-10 or abs(tail - review_tail) > 1e-10:
        raise RuntimeError(f"Cash distribution does not reproduce review data: bins {gap}, tail {tail} vs {review_tail}")
    meta = dict(description="Local MPC against cash on hand x=(1+r)a+T+y, median beta, five persistent states; "
                "revised linear-policy model (MPC exact: slope of the piecewise-linear c(x) on [x_j,x_j+1], "
                "reported at the left knot; 1 below the kink)",
                r_quarterly=m.r, gdp_usd=GDP_USD, bin_usd=COH_BIN_USD, series=series_meta,
                coh_min_note="a=0 and the lowest transitory atom at the lower edge of the represented "
                             f"noise support (mu - {TRUNC:g} sd)",
                check_vs_review_5k_bins_max_abs_gap=gap, tail_over125k=tail)
    return panel, dist, meta


def build_wealth_panel(m):
    b_low = 0
    z = int(np.searchsorted(np.cumsum(m.pz), .5, side="left"))
    k = int(np.flatnonzero(m.q > 0)[0])
    income = float(m.base[z][k])
    cash = (1 + m.r) * m.a + m.transfer + income
    xp, cp = m.x_pts[b_low, z], m.c_pts[b_low, z]
    slope, _, _ = _policy_coefficients(cash, xp, cp)
    df = pd.DataFrame(dict(asset=m.a, wealth_distribution=m.D.sum(axis=(0, 1)),
                           low_income_mpc=slope, low_income_consumption=_eval_policy(cash, xp, cp)))
    meta = dict(low_income_state=dict(beta_idx=b_low, beta=float(m.beta[b_low]), perm_idx=z, atom_idx=k,
                                      income_model=income, noise_factor=1.0),
                definition="lowest beta, persistent state containing the "
                           "median, lowest transitory atom; revised model evaluated at the atom's mean income",
                note="The review PNG figure1a_consumption_zoom2p5 instead used median beta, bottom-10% persistent "
                     "state and mean transitory income.",
                mpc_concept="local MPC: exact slope of the piecewise-linear policy; 1 below the kink")
    return df, meta


def build_targeting(m, with_ge=True):
    r = pd.read_csv(REVIEW / "targeting_responses.csv")
    tmeta = json.loads((REVIEW / "targeting_metadata.json").read_text())
    info = {round(float(x["recipient_share"]), 10): x for x in tmeta["recipients"]}
    r = r[r.shock_pct > 0].reset_index(drop=True)
    gdp = m.annual_gdp
    out = pd.DataFrame(dict(size_pct=r.shock_pct / 100, transfer0=gdp * r.shock_pct / 100))
    out["impact_c0_lin"] = r.linear * gdp / 100
    out["impact_c0_nl"] = r.nonlinear * gdp / 100
    out["impact_c0_share_annual_gdp_lin"] = r.linear / 100
    out["impact_c0_share_annual_gdp_nl"] = r.nonlinear / 100
    out["impact_mpc_lin"] = out.impact_c0_lin / out.transfer0
    out["impact_mpc_nl"] = out.impact_c0_nl / out.transfer0
    out["recipient_share"] = r.recipient_share
    out["recipient_share_pct"] = (100 * r.recipient_share).round(8)
    out["recipient_mass"] = [info[round(s, 10)]["actual_recipient_mass"] for s in r.recipient_share]
    out["recipient_cutoff_income"] = [info[round(s, 10)]["income_cutoff"] for s in r.recipient_share]
    out = out.astype({"recipient_cutoff_income": float})
    meta = out.drop_duplicates("recipient_share")[["recipient_share", "recipient_mass", "recipient_cutoff_income"]]
    meta = meta.sort_values("recipient_share", ascending=False)

    if not with_ge:
        return out, meta, None, dict(pe_source=str(REVIEW / "targeting_responses.csv"))
    pe = pd.read_csv(REVIEW / "pe_lnl_by_recipient_share.csv")
    ge = pd.read_csv(REVISED_TARGETING / "targeting_lnl_by_recipient_share.csv")
    ge = ge[["recipient_share", "ge_lnl_10", "ge_y0_lin_10", "ge_y0_nl_10"]]
    pe["key"], ge = pe.recipient_share.round(10), ge.assign(key=ge.recipient_share.round(10)).drop(columns="recipient_share")
    by = pe.merge(ge, on="key", how="left", validate="one_to_one")
    by["recipient_share"] = by.key
    if by.ge_lnl_10.isna().any():
        raise RuntimeError("Missing revised GE ratio for a recipient share")
    share = pd.DataFrame(dict(recipient_share=by.recipient_share, recipient_share_pct=(100 * by.recipient_share).round(8),
                              recipient_mass=by.actual_recipient_mass, pe_c0_lin_10=by.pe_linear_model,
                              pe_c0_nl_10=by.pe_nonlinear_model, pe_lnl_10=by.pe_lnl_10,
                              ge_y0_lin_10=by.ge_y0_lin_10, ge_y0_nl_10=by.ge_y0_nl_10, ge_lnl_10=by.ge_lnl_10))
    ge_copy = TARGET / "ge_lnl_by_recipient_share.csv"
    ge_gap = None
    if ge_copy.exists():
        g = pd.read_csv(ge_copy).assign(key=lambda d: d.recipient_share.round(10)).merge(
            share.assign(key=share.recipient_share.round(10)), on="key", suffixes=("_copy", ""))
        ge_gap = float(np.max(np.abs(g.ge_lnl_10_copy - g.ge_lnl_10)))
    prov = dict(pe_source=str(REVIEW / "targeting_responses.csv"), pe_by_share_source=str(REVIEW / "pe_lnl_by_recipient_share.csv"),
                ge_by_share_source=str(REVISED_TARGETING / "targeting_lnl_by_recipient_share.csv"),
                ge_ratio_gap_vs_main_session_ge_lnl_by_recipient_share=ge_gap,
                units="impact_c0_* model units (quarterly GDP); *_share_annual_gdp_* fraction of annual GDP; "
                      "pe_c0_*_10 model units; aggregate transfer fixed, divided among recipients")
    return out, meta, share, prov


def build_arrivals():
    g = pd.read_csv(ARRIVALS)
    out = pd.DataFrame(dict(sweep=g.sweep, lambda_eta=g.lambda_eta, lambda_epsilon=g.lambda_epsilon,
                            beta_mean=g.beta_mean, beta_sd=g.beta_sd,
                            assets_to_annual_gdp=g.A_ss / 4.0,
                            calibrated=g.calibrated.map(lambda v: "True" if str(v).strip().lower() in ("true", "1") else "False"),
                            constrained_share_pct=g.constrained_share_pct,
                            lnl_0p5pct=g.lnl_0p5pct, lnl_1pct=g.lnl_1pct, lnl_10pct=g.lnl_10pct))
    return out, dict(source=str(ARRIVALS), source_sha256=sha(ARRIVALS),
                     note="beta_mean/beta_sd calibrated in every cell to A/Y = 1 and MPC = .25; ge_* omitted")


def validate(written, layers=LAYERS):
    report = dict(columns={})
    for rel, cols in required_files(layers).items():
        header = pd.read_csv(OUT / rel, nrows=0).columns.tolist()
        missing = [c for c in cols if c not in header]
        report["columns"][rel] = dict(missing=missing, ok=not missing)
        if missing:
            raise RuntimeError(f"{rel} misses MATLAB columns {missing}")

    report["files_written"] = [str(p.relative_to(OUT)) for p in written]
    return report


def main():
    ap = argparse.ArgumentParser(description="".split("\n")[0])
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--layer", choices=SELECTIONS, default="all",
                    help="convert the results of the layers up to this one (default: all)")
    args = ap.parse_args()
    layers = conversion_layers(args.layer, WORK)
    started = time.perf_counter()
    m = NoiseModel.load(CASE)
    meta = json.loads((CASE / "metadata.json").read_text())
    written, provenance = [], dict(model_case=str(CASE), model_npz_sha256=sha(CASE / "model.npz"),
        sigma_xi=m.sd, n_a=m.na, annual_gdp_model=m.annual_gdp, review_data=str(REVIEW), files={})

    with Pool(args.workers, initializer=_init_worker) as pool:
        decomp, dprov = build_decomposition(m, meta, pool)
        panel, dist, coh_meta = build_coh(m, pool)

    second = pd.DataFrame(dict(size_pct=decomp.shock_pct / 100, shock_pct=decomp.shock_pct,
        constrained_share=decomp.constrained_share, impact_nonlinear=decomp.nonlinear,
        impact_linear_ad2nd=decomp.linear, impact_seminonlinear=decomp.seminonlinear,
        impact_hybrid=decomp.hybrid))
    written.append(write_csv(second, PE_MAIN / "transfer_second_order_share_approx.csv"))
    provenance["files"]["transfer_second_order_share_approx.csv"] = dict(
        columns="impact_* model units (level change of quarterly consumption); constrained_share fraction; "
                "shock_pct % of annual GDP; includes the zero-transfer row (Lambda(0))",
        constrained_share_source=str(REVIEW / "baseline_constrained_share.csv"),
        decomposition="export_pe_paper_figures.group_levels on every constrained-share grid point; "
                      "linear=C1*delta, semi=lambda0*delta+dU, hybrid=dK+(C1-lambda0)*delta", **dprov)

    ku = decomp[decomp.shock_pct > 0]
    lam0, C1 = dprov["lambda_zero"], dprov["C1"]
    kuf = pd.DataFrame(dict(size_pct=ku.shock_pct / 100, shock_pct_annual_gdp=ku.shock_pct,
        K_nonlinear=ku.dcon, K_resolved_AD_first=lam0 * ku.delta,
        U_nonlinear=ku.dunc, U_resolved_AD_first=(C1 - lam0) * ku.delta,
        total_nonlinear=ku.nonlinear, total_resolved_AD_first=ku.linear))
    written.append(write_csv(kuf, PE_MAIN / "transfer_K_U_total_resolved_consumption_AD.csv"))
    provenance["files"]["transfer_K_U_total_resolved_consumption_AD.csv"] = dict(
        columns="model units; K = initially constrained (cash <= kink before the transfer), U = the rest; "
                "*_resolved_AD_first = exact first-order (C1, lambda0 from metadata.json)",
        source="same decomposition as transfer_second_order_share_approx.csv")

    main_summary, prov = summary_from_scenario("baseline")
    written.append(write_csv(main_summary, PE_MAIN / "transfer_experiment_summary.csv"))
    provenance["files"]["transfer_experiment_summary.csv"] = prov

    hist_src = REVIEW / "mpc_histogram.csv"
    hist = pd.read_csv(hist_src)
    written.append(write_csv(hist, PE_MAIN / "mpc_hist_marginal_bins.csv"))
    provenance["files"]["mpc_hist_marginal_bins.csv"] = dict(source=str(hist_src), source_sha256=sha(hist_src),
        concept="local (marginal) MPC integrated over the continuous noise; mass sums to the 8-sd support mass")
    summary_json = dict(marginal=dict(mean=C1, mean_from_bins=float((.5 * (hist.bin_left + hist.bin_right) * hist.share).sum()),
                                      ge099=float(hist.share[hist.bin_left >= .99 - 1e-12].sum())),
                        thousand=dict(mean=float(meta["mpc_1000"])),
                        constrained_share_a0=lam0, transfer_1k_model_units=1000 / USD_PER_UNIT, transfer_1k_usd=1000.,
                        source=str(CASE / "metadata.json"))
    p = PE_MAIN / "mpc_marginal_vs_1k_summary.json"
    p.write_text(json.dumps(summary_json, indent=1) + "\n"); written.append(p)

    written.append(write_csv(panel, PE_MAIN / "figure1a_coh_mpc_panel_data.csv"))
    written.append(write_csv(dist, PE_MAIN / "figure1a_coh_distribution.csv"))
    p = PE_MAIN / "figure1a_coh_mpc_panel_data_meta.json"
    p.write_text(json.dumps(coh_meta, indent=2) + "\n"); written.append(p)
    provenance["files"]["figure1a_coh_*.csv"] = dict(source="saved model x_pts/c_pts (panel); "
        "export_pe_paper_figures.cash_cdf on $500 edges to $400K, last bin open (distribution)",
        units="coh, bin_lo/bin_hi model units (quarterly GDP per capita; $ = model * gdp_usd/4)")

    wealth, wmeta = build_wealth_panel(m)
    written.append(write_csv(wealth, PE_MAIN / "figure1a_wealth_mpc_panel_data.csv"))
    p = PE_MAIN / "figure1a_wealth_mpc_panel_data_meta.json"
    p.write_text(json.dumps(wmeta, indent=2) + "\n"); written.append(p)
    provenance["files"]["figure1a_wealth_mpc_panel_data.csv"] = dict(
        source="saved model a, D (wealth_distribution = D summed over beta and persistent states) and policy", **wmeta)

    if "scenarios" in layers:
        for name, key in SCENARIOS.items():
            df, prov = summary_from_scenario(key)
            written.append(write_csv(df, PE_SCEN / f"{name}_experiment_summary.csv"))
            provenance["files"][f"{name}_experiment_summary.csv"] = prov
        df, prov = summary_from_scenario("arrival_e250")
        written.append(write_csv(df, PE_E250 / "transfer_experiment_summary.csv"))
        provenance["files"]["lambda_sweep/income_estarr_h237_e250_noise0/transfer_experiment_summary.csv"] = prov

    tgt, tmeta, share, tprov = build_targeting(m, with_ge="targeting_share" in layers)
    written.append(write_csv(tgt, TARGET / "pe_targeting_share_comparison.csv"))
    written.append(write_csv(tmeta, TARGET / "pe_targeting_share_metadata.csv"))
    if share is not None:
        written.append(write_csv(share, TARGET / "targeting_lnl_by_recipient_share.csv"))
    provenance["files"]["targeting_share_comparison (PE files)"] = tprov

    if "scenarios" in layers:
        arr, aprov = build_arrivals()
        written.append(write_csv(arr, ARR_OUT / "lambda_lnl_grid.csv"))
        provenance["files"]["reports/estimated_arrivals/lambda_lnl_grid.csv"] = aprov

    provenance["layers"] = list(layers)
    report = validate(written, layers)
    provenance["not_produced"] = UNPRODUCIBLE
    provenance["validation"] = report
    provenance["seconds"] = time.perf_counter() - started
    p = OUT / "PE/pe_provenance.json"
    p.write_text(json.dumps(provenance, indent=2, default=float) + "\n")
    print(f"\nWrote {len(written)} files under {OUT}")
    print(f"provenance + validation: {p}")


if __name__ == "__main__":
    main()
