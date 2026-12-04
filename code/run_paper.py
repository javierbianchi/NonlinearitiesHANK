# Runs the whole replication as 12 stages and 9 layers, with `--check`, `--list`, `--dry-run`, `--layer`, `--part` and `--from`. It calls each script below, logs each stage to `logs_run_paper/`, and runs MATLAB for the income process and figures.
from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

CODE = Path(__file__).resolve().parent
WORK = CODE.parent
LN = WORK/"results"
ROBUST = WORK/"results_numerical_robustness"
SCENARIO_KEYS = ("baseline", "repA1", "repA4", "stochbeta", "mort", "halftr", "ndl", "labor", "ars")
H_GRID_ANTICIPATED = ("0.1", "0.5", "1", "2", "3", "4", "5", "6", "7", "8", "9", "10")
ONE_PCT_GDP_IN_MEAN_INCOME = 0.04/0.866
NOISE_LEVELS = (".001", ".0025", ".01", ".02", ".05")
FIGURE_VARIANTS = ("sd0.01", "na640", "na960", "na3200", "na9000", "na10000", "na11000")
EVERY = ("every",)
from pipeline_layers import (DESCRIPTIONS, LAYERS, MAIN_LAYERS, REQUIRES, SENTINELS,
                             layers_of, required_layers)


@dataclass
class Command:
    args: list
    env: dict = field(default_factory=dict)
    matlab: bool = False
    layers: tuple = ("baseline",)

    def runs_in(self, selection):
        return self.layers == EVERY or bool(set(self.layers) & set(layers_of(selection)))

    def resolved(self, selection):
        return Command([str(a).replace("{layer}", selection) if isinstance(a, str) else a for a in self.args],
                       self.env, self.matlab, self.layers)

    def argv(self, dry_run=False):
        if self.matlab:
            if dry_run:
                exe = os.environ.get("MATLAB_EXE") or shutil.which("matlab") or "matlab"
            else:
                from matlab_discretization_KV import resolve_matlab_executable
                exe = resolve_matlab_executable()
            flags = [] if sys.platform == "win32" else ["-nodisplay"]
            return [exe, *flags, "-batch", self.args[0]]
        return [sys.executable, *[str(a) for a in self.args]]


@dataclass
class Stage:
    name: str
    produces: str
    commands: list


def _layers(layer):
    return layer if isinstance(layer, tuple) else (layer,)


def py(*args, layer="baseline", **env):
    return Command(list(args), env, layers=_layers(layer))


def matlab(folder, call, layer="baseline"):
    return Command([f"cd('{folder.as_posix()}'); {call}"], matlab=True, layers=_layers(layer))


CAMPAIGN = ("run_ge_campaign.py", "--workers", "8")
STAGES = [
    Stage("income",
          "KV income discretization (11 persistent x 5 transitory states) and the arrival-rate processes",
          [py("matlab_discretization_KV.py", "--work", WORK),
           matlab(WORK/"matlab/income_process", "export_estarr_lambda_sweep", layer="scenarios")]),
    Stage("calibration",
          "results/calibration: discount factors (and chi) of the baseline and every scenario",
          [py("calibration.py", "--keys", "baseline"),
           py("calibration.py", "--keys", "repA1", "repA4", "stochbeta", "mort", "halftr", "ndl",
              "ars", "labor", "--jobs", "8", layer="scenarios")]),
    Stage("pe",
          "results/na800: baseline (noise volatility 0.005), household Jacobians",
          [py("model_setup.py"),
           py("run_pe_paper.py"),
           py("validate_density.py", "--root", LN/"na800"),
           py("finalize_pe_results.py"),
           py("household_jacobian.py", "--case", LN/"na800/sd0.005", "--T", "200", "--build",
              "--output", LN/"paper_review/household_jacobian_baseline_800_T200.npz"),
           py("build_fd_household_jacobian.py"),
           py("export_pe_paper_figures.py", "--prepare-only"),
           py("export_pe_paper_figures.py", "--targeting", "--prepare-only")]),
    Stage("pe_scenarios",
          "PE robustness scenarios and arrival-rate cells (recalibrated)",
          [py("scenarios.py", "--keys", "repA1", "repA4", "stochbeta", "mort", "halftr",
              "ndl", "ars", "labor", layer="scenarios"),
           py("run_arrivals.py", layer="scenarios"),
           py("compute_pe_scenario_figures.py", "--keys", "baseline"),
           py("compute_pe_scenario_figures.py", "--keys", *SCENARIO_KEYS[1:], "arrival_e250", layer="scenarios")]),
    Stage("ge",
          "paper_review/revised_results/GE: transfers, FTPL, targeting, closures, other shocks",
          [py("build_ge_scenario_plan.py", layer=("baseline", "scenarios")),
           py("run_ge_paper.py", "--scenarios", "ge1_baseline", "--adaptive", "--workers", "8"),
           py("run_ge_fixed_share.py", "--workers", "8", layer="fixed_share"),
           py(*CAMPAIGN, "--lane", "affine", "--scenario-ids", "ge6_flex_union", "--omit-other-shocks",
              "--progress-name", "flex_prices", layer="flex_prices"),
           py(*CAMPAIGN, "--lane", "targeting", "--tasks", "recipient_share_1pct",
              "--progress-name", "targeting_share", layer="targeting_share"),
           py(*CAMPAIGN, "--lane", "other", "--progress-name", "other_shocks", layer="other_shocks"),
           py("run_ge_paper.py", "--scenarios", "ge5_ftpl", "--adaptive", "--workers", "8", layer="closures"),
           py(*CAMPAIGN, "--lane", "affine", "--scenario-ids", "ge9_stickyp_hh", "ge2_fixedr", "ge3_tightrule",
              "ge4_nominal", "ge8_stickyp_union", "--omit-other-shocks", "--progress-name", "closures", layer="closures"),
           py(*CAMPAIGN, "--lane", "targeting", "--tasks", "targeted_bottom50", "targeted_bottom20",
              "targeted_everyone", "contractions_expansions", "--progress-name", "targeting_appendix",
              layer="appendix"),
           py(*CAMPAIGN, "--lane", "affine", "--scenario-ids", "ge7_flex_hh", "--omit-other-shocks",
              "--progress-name", "flex_hh", layer="appendix")]),
    Stage("shocks",
          "across_shocks: announced transfers (Figure 8b) and the Appendix H grid",
          [py("run_anticipated_income_ge.py", layer="other_shocks"),
           py("run_anticipated_income_ge.py", "--root",
              WORK/"results/across_shocks/anticipated_ge_extended_annual5", "--workers", "8",
              "--amounts", "0.10", "0.15", "0.20",
              "--warm-root", WORK/"results/across_shocks/anticipated_ge", layer="other_shocks"),
           py("run_anticipated_income_ge.py", "--root",
              WORK/"results/across_shocks/anticipated_ge_1pct",
              "--workers", "8", "--fractions", "0.046189376443418", layer="other_shocks"),
           py("run_anticipated_income_ge.py", "--root",
              WORK/"results/across_shocks/anticipated_ge_grid", "--workers", "8",
              "--fractions", *[repr(round(float(x)*ONE_PCT_GDP_IN_MEAN_INCOME, 15)) for x in H_GRID_ANTICIPATED],
              layer="appendix")]),
    Stage("robustness",
          "noise volatilities (results/na800) and 640/960-point grids "
          "(results_numerical_robustness): Figure C.2",
          [py("run_pe_paper.py", "--levels", *NOISE_LEVELS, layer="appendix"),
           py("validate_density.py", "--root", LN/"na800", "--levels", *NOISE_LEVELS, layer="appendix"),
           py("finalize_pe_results.py", "--levels", ".005", *NOISE_LEVELS, layer="appendix"),
           py("run_pe_paper.py", "--levels", ".005", "--n-a", "640", "--out-dir", ROBUST/"pe/na640",
              layer="appendix"),
           py("run_pe_paper.py", "--levels", ".005", "--n-a", "960", "--out-dir", ROBUST/"pe/na960",
              layer="appendix"),
           py("run_ge_paper.py", "--model", ROBUST/"pe/na640/sd0.005", "--root", ROBUST/"ge/na640",
              "--scenarios", "ge1_baseline", "--adaptive", "--workers", "8", layer="appendix"),
           py("run_ge_paper.py", "--model", ROBUST/"pe/na960/sd0.005", "--root", ROBUST/"ge/na960",
              "--scenarios", "ge1_baseline", "--adaptive", "--workers", "8", layer="appendix"),
           py(CODE/"numerical_robustness/figure_data.py", layer="appendix")]),
    Stage("higher_order",
          "results/paper_figdata: higher-order figure inputs and finite-difference check",
          [py("prepare_higher_order_figures.py", layer="appendix")]),
    Stage("matlab_root",
          "results/paper_matlab_root: results in the layout the MATLAB figures read",
          [py("build_matlab_root.py", "--workers", "8", "--layer", "{layer}", layer=EVERY),
           py("build_matlab_root_ge.py", "--layer", "{layer}", layer=EVERY),
           py("export_other_shocks_grid.py", layer="appendix")]),
    Stage("tables",
          "appendix model cases (including six low-noise grids), validated Tables A.1-A.4 and C.1-C.3; "
          "the fourth_order layer solves only the 10,000-point model of Figure 4",
          [py("prepare_appendix_cases.py", "--cases", "na10000", layer="fourth_order"),
           py("prepare_appendix_cases.py", layer="appendix"),
           py("update_derivative_index.py", layer="appendix"),
           py("prepare_table_c1.py", layer="appendix"),
           py("appendix_robustness_tables.py", layer="appendix"),
           py("prepare_calibration_tables.py", layer="appendix")]),
    Stage("figure_data",
          "current-paper figure inputs, exported from this run's validated model results",
          [py("prepare_paper_figure_inputs.py", "--layer", "{layer}", layer=EVERY),
           py("prepare_mixed_grid_orders.py", layer="fourth_order"),
           py("prepare_current_paper_figures.py", layer="appendix")]),
    Stage("figures",
          "the paper's PDFs of the selection, validated and copied into flat figures/",
          [matlab(WORK/"matlab", "callfigs('strict', '{layer}')", layer=EVERY),
           py("validate_current_paper_figures.py", "--layer", "{layer}", layer=EVERY),
           py("collect_paper_figures.py", "--map", "inputs/current_paper_figure_map.csv", "--flat", "--out", "figures",
              "--layer", "{layer}", layer=EVERY)]),
]


def main():
    names = [s.name for s in STAGES]
    parser = argparse.ArgumentParser()
    parser.add_argument("--stages", nargs="+", choices=names)
    parser.add_argument("--from", dest="start", choices=names)
    parser.add_argument("--list", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--check", action="store_true", help="Check code, dependencies and MATLAB without model solves")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--part", choices=("all", "main", "appendix"), default="all",
                       help="main: the main-text layers in order; appendix: the appendix figures and tables, "
                            "after the main part; all (default): everything")
    group.add_argument("--layer", choices=LAYERS, help="run one layer; the layers it needs must have run (see --list)")
    args = parser.parse_args()
    selection = args.layer or args.part
    selected = STAGES
    if args.stages:
        selected = [s for s in STAGES if s.name in args.stages]
    elif args.start:
        selected = STAGES[names.index(args.start):]
    if args.list:
        print("Layers (the main part runs the first eight in order):")
        for number, layer in enumerate(LAYERS, 1):
            stages = [s.name for s in STAGES if any(layer in c.layers for c in s.commands)]
            needs = ", ".join(REQUIRES[layer]) if layer != "appendix" else "every main layer"
            print(f"  {number}. {layer:16s} {DESCRIPTIONS[layer]}  [{', '.join(stages)}]  needs: {needs or 'nothing'}")
        print("Stages:")
        for s in STAGES:
            print(f"  {s.name:17s} {s.produces}")
        return
    if args.check:
        import ast
        import importlib.util
        import csv, re

        def active_text(source):
            return re.sub(r"(?<!\\)%.*", "", source)

        def key(name):
            path = Path(name.strip().replace("\\", "/"))
            return (path.name if path.suffix else path.name + ".pdf").casefold()

        errors = []
        print(f"Bundle root: {WORK}")
        checked = set()
        for stage in selected:
            for command in stage.commands:
                if command.matlab:
                    continue
                path = Path(command.args[0])
                if not path.is_absolute():
                    path = CODE/path
                path = path.resolve()
                if not path.is_relative_to(WORK.resolve()) or not path.is_file():
                    errors.append(f"Missing/nonlocal Python producer: {path}")
                    continue
                if path in checked:
                    continue
                checked.add(path)
                try:
                    ast.parse(path.read_text(encoding="utf-8-sig"), filename=str(path))
                except SyntaxError as exc:
                    errors.append(str(exc))
        for package in ("numpy", "scipy", "pandas", "numba", "fitz", "sequence_jacobian"):
            if importlib.util.find_spec(package) is None:
                errors.append(f"Missing Python dependency: {package}")
        if any(command.matlab for stage in selected for command in stage.commands):
            try:
                from matlab_discretization_KV import resolve_matlab_executable
                print(f"MATLAB: {resolve_matlab_executable()}")
            except (RuntimeError, FileNotFoundError) as exc:
                errors.append(str(exc))
        for folder in (WORK/"inputs/KV_process", WORK/"inputs/figure_layout", WORK/"inputs/appendix_tables"):
            if not folder.is_dir():
                errors.append(f"Missing supplied input directory: {folder}")
        for filename, count in (("current_paper_figure_map.csv", 62),):
            path = WORK/"inputs"/filename
            try:
                with path.open(newline="", encoding="utf-8-sig") as stream:
                    rows = list(csv.DictReader(stream))
                if len(rows) != count or len({key(row["paper_file"]) for row in rows}) != count:
                    errors.append(f"Invalid {count}-asset contract: {path}")
                for row in rows:
                    producer = (WORK/row["generated"]).resolve()
                    if not producer.is_relative_to(WORK.resolve()) or row["generated"].replace("\\", "/").startswith(("figures/", "paper_figures/")):
                        errors.append(f"Nonlocal or collected producer in {path.name}: {row['generated']}")
            except (OSError, KeyError, ValueError) as exc:
                errors.append(f"Cannot validate supplied contract {path}: {exc}")
        try:
            template = active_text((WORK/"figures_only.tex").read_text(encoding="utf-8-sig"))
            includes = re.findall(r"\\includegraphics(?:\s*\[[^\]]*\])?\s*\{([^{}]+)\}", template, re.S)
            with (WORK/"inputs/current_paper_figure_map.csv").open(newline="", encoding="utf-8-sig") as stream:
                paper_rows = list(csv.DictReader(stream))
            if {key(name) for name in includes} != {key(row["paper_file"]) for row in paper_rows}:
                errors.append("figures_only.tex image names differ from the current-paper figure map.")
            if any("/" in name or "\\" in name for name in includes):
                errors.append("Packet graphics must use bare filenames.")
            if re.findall(r"\\graphicspath\{((?:\{[^}]+\})+)\}", template) != ["{figures/}"]:
                errors.append("Packet must use one global figures graphics path.")
        except (OSError, KeyError, ValueError) as exc:
            errors.append(f"Cannot validate the supplied packet source: {exc}")
        for name in ("psid_empirical_moments.csv",):
            if not (WORK/"inputs/appendix_tables"/name).is_file():
                errors.append(f"Missing supplied table input: {name}")
        print(f"Checked {len(checked)} Python producers in {len(selected)} ordered stages; numerical solves: 0.")
        if errors:
            for message in errors:
                print("ERROR: " + message)
            return 1
        print("Full-paper pipeline prerequisites and producer syntax passed.")
        return 0
    if not args.dry_run:
        for layer in required_layers(selection):
            missing = [rel for rel in SENTINELS.get(layer, ()) if not (WORK/rel).exists()]
            if missing:
                option = "--part main" if layer in MAIN_LAYERS and selection == "appendix" else f"--layer {layer}"
                print(f"{selection} reads the results of the layer {layer!r}. Run first:\n"
                      f"  python code/run_paper.py {option}\nMissing: " + ", ".join(missing))
                return 1
    logs = WORK/"logs_run_paper"
    print(f"Selection: {selection} ({', '.join(layers_of(selection))})", flush=True)
    for stage in selected:
        commands = [c.resolved(selection) for c in stage.commands if c.runs_in(selection)]
        if not commands:
            continue
        print(f"\n=== {stage.name}: {stage.produces}", flush=True)
        for command in commands:
            argv = command.argv(dry_run=args.dry_run)
            shown = " ".join(f'"{a}"' if " " in str(a) else str(a) for a in argv)
            prefix = " ".join(f"{k}={v}" for k, v in command.env.items())
            print(f"  {prefix+' ' if prefix else ''}{shown}", flush=True)
            if args.dry_run:
                continue
            logs.mkdir(exist_ok=True)
            env = {**os.environ, **command.env}
            env.pop("LINEAR_NOISE_CALIBRATION", None)
            env.update(SMALL_IS_SMALL_WORK=str(WORK),
                       SMALL_IS_SMALL_ARTIFACT_ROOT=str(WORK/"results/paper_matlab_root"),
                       SMALL_IS_SMALL_PYTHON=sys.executable,
                       SMALL_IS_SMALL_FIGURE_DIR="", NR_FIG_OUT="")
            started = time.perf_counter()
            log = logs/f"{stage.name}.log"
            with log.open("a", encoding="utf-8") as stream:
                stream.write(f"\n### {time.strftime('%Y-%m-%d %H:%M:%S')} {shown}\n")
                stream.flush()
                code = subprocess.call(argv, cwd=CODE, env=env, stdout=stream, stderr=subprocess.STDOUT)
            print(f"    exit {code} after {time.perf_counter()-started:.0f}s (log: {log})", flush=True)
            if code:
                sys.exit(f"Stage {stage.name} failed; see {log}")


if __name__ == "__main__":
    raise SystemExit(main())
