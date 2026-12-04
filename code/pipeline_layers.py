# Defines the 9 layers, which layers each one needs, and the "sentinel" file that shows a layer has run.
from __future__ import annotations

MAIN_LAYERS = ("baseline", "fixed_share", "flex_prices", "targeting_share",
               "fourth_order", "scenarios", "other_shocks", "closures")
APPENDIX = "appendix"
LAYERS = MAIN_LAYERS + (APPENDIX,)
SELECTIONS = ("all", "main") + LAYERS

DESCRIPTIONS = {
    "baseline": "Baseline PE model (800 points) and baseline GE closure",
    "fixed_share": "GE response with the constrained set fixed at t = 0",
    "flex_prices": "GE closure with approximately flexible prices and union labor",
    "targeting_share": "GE response by share of transfer recipients",
    "fourth_order": "10,000-point model for the fourth-order approximation",
    "scenarios": "PE robustness scenarios and arrival-rate cells",
    "other_shocks": "Monetary, TFP, discount-factor and labor-tax shocks; announced transfer",
    "closures": "The other GE closures of Figure 7 (FTPL, real rate, fiscal rule, nominal bonds, sticky prices)",
    "appendix": "Computations used only by the remaining appendix figures and tables",
}

SENTINELS = {
    "baseline": ("results/na800/sd0.005/model.npz",
                 "results/paper_review/revised_results/GE/outputs_ge_scenarios/ge1_baseline__experiment_summary.csv"),
    "fixed_share": ("results/ge_fixed_share/ge1_baseline_fixed_share_irf_1pct.csv",),
    "flex_prices": ("results/paper_review/revised_results/GE/outputs_ge_scenarios/ge6_flex_union__experiment_summary.csv",),
    "targeting_share": ("results/paper_review/revised_results/targeting_share_comparison/targeting_lnl_by_recipient_share.csv",),
    "fourth_order": ("output/knot_table_kv/na10000/derivatives.json",),
    "scenarios": ("results/paper_review/scenarios/labor/model.npz",
                  "results/pe_data/scenarios/arrival_e250/responses.csv"),
    "other_shocks": ("results/paper_review/revised_results/GE/outputs_ge_other_shocks_final/final_tau_hank_pos.csv",
                     "results/across_shocks/anticipated_ge_extended_annual5/summary.csv"),
    "closures": ("results/paper_review/revised_results/GE/outputs_ge_scenarios/ge5_ftpl__experiment_summary.csv",
                 "results/paper_review/revised_results/GE/outputs_ge_scenarios/ge9_stickyp_hh__experiment_summary.csv"),
    "appendix": ("results/across_shocks/anticipated_ge_grid/summary.csv",
                 "results/paper_figdata/fd_plateau/derivatives_by_step.csv"),
}

REQUIRES = {
    "baseline": (),
    "fixed_share": ("baseline",),
    "flex_prices": ("baseline",),
    "targeting_share": ("baseline",),
    "fourth_order": ("baseline",),
    "scenarios": ("baseline",),
    "other_shocks": ("baseline",),
    "closures": ("baseline", "scenarios"),
    "appendix": MAIN_LAYERS,
}


def layers_of(selection):
    if selection == "all":
        return LAYERS
    if selection == "main":
        return MAIN_LAYERS
    if selection in LAYERS:
        return (selection,)
    raise ValueError(f"Unknown layer or part: {selection}")


def required_layers(selection):
    chosen = layers_of(selection)
    needed = {layer for chosen_layer in chosen for layer in REQUIRES[chosen_layer]} - set(chosen)
    return tuple(layer for layer in LAYERS if layer in needed)


def completed(layer, root):
    return all((root / path).exists() for path in SENTINELS[layer])


def conversion_layers(selection, root):
    chosen = set(layers_of(selection))
    return tuple(layer for layer in LAYERS if layer in chosen or completed(layer, root))
