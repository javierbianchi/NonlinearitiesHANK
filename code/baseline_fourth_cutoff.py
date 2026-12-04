# Checks where the 10,000-point fourth order and the 800-point orders 1–3 can be combined (Figure 4).
from __future__ import annotations

import datetime
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import tempfile
import time
import uuid

for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_name, "1")
os.environ.setdefault("NUMBA_CACHE_DIR", str(Path(tempfile.gettempdir()) / "small_is_small_numba_cache"))

SCHEMA = "mixed_baseline_fourth_upper_crossing_v1"
BASE_CASE = Path("results/na800/sd0.005")
FINE_CASE = Path("output/kv_variants/na10000")
BASE_DERIVATIVE = Path("output/knot_table_kv/sd0.005/derivatives.json")
FINE_DERIVATIVE = Path("output/knot_table_kv/na10000/derivatives.json")
DESTINATION = Path("output/baseline_fourth_na10000_update/mixed_cutoff_validation.json")
ECONOMIC_ARRAYS = ("beta", "beta_weights", "P", "pz", "eps", "q", "base")
CODE_FILES = (
    "baseline_fourth_cutoff.py", "saved_model_impact.py", "household_model.py",
    "model_setup.py", "integration_compiled.py", "integration.py",
    "transition_paths.py",
)
REFERENCE_FILES = (
    Path("output/appendix_tables/metrics_cases/sd0.005.json"),
    Path("output/appendix_tables/metrics_cases/na10000.json"),
)


def _sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _payload_sha(value):
    payload = {k:v for k,v in value.items() if k != "result_payload_sha256"}
    return hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def _input_hashes(root):
    required = [
        BASE_CASE / "model.npz", BASE_CASE / "model_metadata.json", BASE_DERIVATIVE,
        FINE_CASE / "model.npz", FINE_CASE / "model_metadata.json", FINE_DERIVATIVE,
    ] + [Path("code") / name for name in CODE_FILES]
    for relative in required:
        if not (root / relative).is_file():
            raise FileNotFoundError(f"Mixed-cutoff input missing: {root / relative}")
    optional = [relative for relative in REFERENCE_FILES if (root / relative).is_file()]
    return {relative.as_posix(): _sha(root / relative) for relative in required + optional}


def _atomic_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name("." + path.name + "." + uuid.uuid4().hex + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False), encoding="utf-8")
    for attempt in range(200):
        try:
            temporary.replace(path)
            return
        except PermissionError:
            if attempt == 199:
                raise
            time.sleep(.1)


def prepare(root=None):
    root = Path(root).resolve() if root is not None else Path(__file__).resolve().parents[1]
    sources = _input_hashes(root)
    if _sha(Path(__file__)) != sources["code/baseline_fourth_cutoff.py"]:
        raise ValueError("Executing mixed-cutoff module differs from the selected root's module")
    code = root / "code"
    if str(code) not in sys.path:
        sys.path.insert(0, str(code))

    import numpy as np
    import scipy
    import numba

    environment = dict(numpy=np.__version__, scipy=scipy.__version__, numba=numba.__version__)
    destination = root / DESTINATION
    if destination.is_file():
        cached = json.loads(destination.read_text(encoding="utf-8-sig"))
        if (cached.get("schema") == SCHEMA
                and cached.get("root") == str(root)
                and cached.get("source_sha256") == sources
                and cached.get("numeric_environment") == environment
                and cached.get("audit_passed") is True
                and cached.get("result_payload_sha256") == _payload_sha(cached)
                and 0 < cached.get("lower_crossing_pct", -1)
                < cached.get("upper_crossing_pct", -1) < 10):
            return cached

    from scipy.optimize import brentq
    from model_setup import double_exponential_grid
    from household_model import NoiseModel
    from saved_model_impact import CompiledSavedImpactEvaluator
    import household_model
    import model_setup
    import integration_compiled
    import integration
    import transition_paths
    import saved_model_impact

    for module in (
        household_model, model_setup, integration_compiled,
        integration, transition_paths, saved_model_impact,
    ):
        expected = sources["code/" + Path(module.__file__).name]
        if _sha(module.__file__) != expected:
            raise ValueError(f"Loaded dependency differs from selected replication root: {module.__file__}")

    models = [NoiseModel.load(root / path) for path in (BASE_CASE, FINE_CASE)]
    derivatives = [json.loads((root / path).read_text()) for path in (BASE_DERIVATIVE, FINE_DERIVATIVE)]
    coefficients = []
    raw = []
    for model, derivative, case, count in zip(models, derivatives, (BASE_CASE, FINE_CASE), (800, 10000)):
        if model.na != count or model.sd != .005 or model.annual_gdp != 4:
            raise ValueError("Expected frozen sigma=.005, annual GDP=4, and grids800/10000")
        np.testing.assert_array_equal(model.a, double_exponential_grid(0., 4000., count))
        digest = sources[(case / "model.npz").as_posix()]
        if derivative.get("model_sha256", derivative.get("source_model_sha256")) != digest:
            raise ValueError("Knot derivatives do not bind to the saved model")
        if derivative.get("computed_orders") != [1, 2, 3, 4]:
            raise ValueError("All four same-case knot orders must be present")
        if derivative.get("n_a") != count or derivative.get("sd") != model.sd:
            raise ValueError("Derivative dimensions/noise do not match model")
        for name in ("r", "transfer", "annual_gdp"):
            if name in derivative and derivative[name] != getattr(model, name):
                raise ValueError(f"Derivative economic parameter differs from model: {name}")
        for name in ("a",) + ECONOMIC_ARRAYS:
            digest = hashlib.sha256(np.ascontiguousarray(getattr(model, name), dtype=np.float64).tobytes()).hexdigest()
            if derivative.get("input_array_sha256", {}).get(name) != digest:
                raise ValueError(f"Derivative input-array hash differs from model: {name}")
        c = np.asarray([float(derivative["knot"][f"C{n}"]) for n in range(1, 5)])
        if not np.isfinite(c).all():
            raise ValueError("Nonfinite knot coefficient")
        raw.append(c.tolist())
        coefficients.append(np.asarray([25 * .04**n * c[n-1] / math.factorial(n) for n in range(1, 5)]))
    for name in ECONOMIC_ARRAYS:
        np.testing.assert_array_equal(getattr(models[0], name), getattr(models[1], name))
    for name in ("r", "transfer", "annual_gdp"):
        if getattr(models[0], name) != getattr(models[1], name):
            raise ValueError(f"Cross-grid economic input mismatch: {name}")

    baseline, fine = coefficients
    def polynomial(coef, shock):
        return float(sum(coef[n-1] * shock**n for n in range(1, len(coef)+1)))

    audits, samples = [], {}
    with CompiledSavedImpactEvaluator(root / BASE_CASE, workers=2) as evaluator:
        zero = evaluator(0.)
        for delta in (0., .01, .04, .4):
            original, fast = float(models[0].impact(delta)), float(evaluator(delta))
            gap = abs(original - fast)
            if gap > 2e-12:
                raise ValueError("Compiled saved-model level fails original-integrator audit")
            audits.append(dict(delta_model=delta, original=original, compiled=fast, absolute_gap=gap))

        def nonlinear(shock):
            shock = float(shock)
            if shock not in samples:
                samples[shock] = 25 * (float(evaluator(.04 * shock)) - zero)
            return samples[shock]

        def difference(shock):
            nl = nonlinear(shock)
            return abs(polynomial(fine, shock) - nl) - abs(baseline[0] * shock - nl)

        grid = set(np.geomspace(.001, 10., 65).tolist())
        roots = np.polynomial.polynomial.polyroots(
            [fine[0] - baseline[0], fine[1], fine[2], fine[3]])
        for value in roots:
            if abs(value.imag) < 1e-10 and .001 < value.real < 10:
                for factor in (.9999, 1., 1.0001):
                    grid.add(float(value.real * factor))
        grid.update((.25, .3, .35, .5, 1., 10.))
        grid = sorted(grid)
        tolerance = 5e-12
        crossings = []
        previous, previous_gap = grid[0], difference(grid[0])
        initial_gap = previous_gap
        if initial_gap <= tolerance:
            raise ValueError("Unexpected mixed-grid behavior at the lower search bound")
        for shock in grid[1:]:
            gap = difference(shock)
            if abs(gap) <= tolerance:
                continue
            if (gap > 0) != (previous_gap > 0):
                crossing = float(brentq(difference, previous, shock, xtol=2e-12, rtol=1e-12))
                direction = "enters_more_accurate" if previous_gap > 0 else "becomes_less_accurate_upper"
                crossings.append(dict(
                    direction=direction, shock_pct=crossing,
                    bracket_pct=[previous, shock], error_difference=difference(crossing),
                ))
            previous, previous_gap = shock, gap
        if [c["direction"] for c in crossings] != ["enters_more_accurate", "becomes_less_accurate_upper"]:
            raise ValueError(f"Expected precisely the small lower crossing and the later upper crossing: {crossings}")
        lower, upper = (entry["shock_pct"] for entry in crossings)
        root_values = {}
        for name, shock in (("lower", lower), ("upper", upper)):
            root_values[name] = dict(
                shock_pct=shock, nonlinear800=nonlinear(shock), linear800=float(baseline[0]*shock),
                fourth10000=polynomial(fine, shock), error_difference=difference(shock),
                error_difference_below=difference(shock * .9999),
                error_difference_above=difference(shock * 1.0001),
            )
        half = dict(
            shock_pct=.5, nonlinear800=nonlinear(.5), linear800=float(baseline[0]*.5),
            third800=polynomial(baseline[:3], .5), fourth800=polynomial(baseline, .5),
            fourth10000=polynomial(fine, .5),
            grafted_b4_only_not_the_main_curve=polynomial(np.r_[baseline[:3], fine[3]], .5),
        )

    if _input_hashes(root) != sources:
        raise RuntimeError("Mixed-cutoff source inputs changed during validation")
    references = {}
    for label, path in zip(("same_case800", "same_case10000"), REFERENCE_FILES):
        if path.as_posix() in sources:
            record = json.loads((root / path).read_text())
            expected_case, expected_derivative = (BASE_CASE, BASE_DERIVATIVE) if label == "same_case800" else (FINE_CASE, FINE_DERIVATIVE)
            bound = (record.get("source_model_sha256") == sources[(expected_case / "model.npz").as_posix()]
                     and record.get("derivatives_sha256") == sources[expected_derivative.as_posix()])
            references[label] = dict(
                source=path.as_posix(), source_sha256=sources[path.as_posix()], available=bool(bound),
                cutoff_pct=record.get("linear_better_above_T4") if bound else None,
                meaning="Reference only: each nonlinear/linear/fourth curve uses its own common grid",
                source_binding="validated model and coefficient SHA" if bound else "stale reference ignored",
            )
    result = dict(
        schema=SCHEMA, root=str(root), audit_passed=True,
        created_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
        analysis_only=True, model_solves_performed=0, raw_same_case_metrics_changed=False,
        upper_crossing_pct=upper, lower_crossing_pct=lower,
        displayed_upper_three_decimals=f"{upper:.3f}",
        definition="Upper crossing of abs(T4_10000-NL800)-abs(L800-NL800), following its small lower crossing",
        units=dict(shock="percent of annual GDP", response="percent of annual GDP",
                   delta_model=".04*shock_pct", response_percent_gdp="25*(C(delta)-C(0))"),
        series_grids=dict(nonlinear=800, linear=800, second=800, third=800, fourth_all_terms=10000),
        source_paths=dict(
            nonlinear800=BASE_CASE.as_posix(), linear800=BASE_DERIVATIVE.as_posix(),
            fourth10000=FINE_DERIVATIVE.as_posix(), fourth10000_model=FINE_CASE.as_posix(),
        ),
        source_sha256=sources, numeric_environment=environment,
        knot_coefficients=dict(baseline800=raw[0], fourth10000=raw[1]),
        annual_gdp_polynomial_coefficients=dict(baseline800=baseline.tolist(), fourth10000=fine.tolist()),
        slope_difference=float(fine[0]-baseline[0]),
        crossings=crossings, crossing_values=root_values, at_half_percent=half,
        original_integrator_audit=audits,
        maximum_original_integrator_gap=max(item["absolute_gap"] for item in audits),
        search=dict(min_pct=.001, max_pct=10., error_tolerance=5e-12, root_xtol=2e-12,
                    error_gap_at_minimum=initial_gap, nonlinear_evaluations=len(samples)),
        same_case_references=references,
        qualifications=[
            "The upper crossing is not the first point where the mixed-grid fourth curve is worse: it is microscopically worse below the lower crossing because the two grids have different C1.",
            "Replacing only b4 in an800-node coefficient row does not yield the10000-node fourth-order polynomial; all four fine-grid coefficients are required.",
            "Same-case raw C1 metrics are read as references and are never rewritten by this helper.",
        ],
    )
    result["result_payload_sha256"] = _payload_sha(result)
    _atomic_json(destination, result)
    return result
