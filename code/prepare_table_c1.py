# Table C.1.
from __future__ import annotations

import os
for name in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ.setdefault(name, '1')

import argparse
import atexit
import csv
import hashlib
import json
import math
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from scipy.optimize import brentq
from scipy.special import ndtr
from household_model import NoiseModel
from model_setup import double_exponential_grid
from integration import TRUNC, _normal_mass

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'output/appendix_tables'
BASE = ROOT / 'results/na800/sd0.005'
CASES = [('sd0.001', .001, 800), ('sd0.0025', .0025, 800), ('sd0.005', .005, 800),
         ('sd0.05', .05, 800), ('sd0.1', .1, 800),
         ('na400', .005, 400), ('na1600', .005, 1600), ('na9000', .005, 9000), ('na10000', .005, 10000)]
MIN_PCT, MAX_PCT = .001, 10.0


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def local(path):
    path = (ROOT / path).resolve()
    if not path.is_relative_to(ROOT.resolve()):
        raise ValueError(f'Nonlocal input rejected: {path}')
    return path


def atomic_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + f'.{os.getpid()}.tmp')
    temp.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    for attempt in range(8):
        try:
            temp.replace(path)
            return
        except PermissionError:
            if attempt == 7:
                raise
            time.sleep(.2 * (attempt + 1))


def paths(label, sigma, na):
    index_file = OUT / 'derivative_index.json'
    if index_file.is_file():
        index = json.loads(index_file.read_text())
        index = index.get('cases', index)
        if label in index:
            entry = index[label]
            return local(entry['model_case']), local(entry['derivatives_file'])
    model = ROOT / (f'results/na800/sd{sigma:g}' if na == 800 else f'output/kv_variants/{label}')
    return model, ROOT / f'output/knot_table_kv/{label}/derivatives.json'


def constrained_share(model):
    A = (1 + model.r) * model.a + model.transfer
    total = 0.0
    for b in range(model.nb):
        for z in range(model.nz):
            gap = model.x_pts[b, z, 0] - np.repeat(A, model.nk)
            base = np.tile(model.base[z], model.na)
            v = (np.log(np.maximum(gap, np.finfo(float).tiny) / base) - model.mu) / model.sd
            probability = _normal_mass(-TRUNC, np.clip(v, -TRUNC, TRUNC))
            probability = np.where(gap > 0, probability, 0.0)
            weights = np.repeat(model.D[b, z], model.nk) * np.tile(model.q, model.na)
            total += float(weights @ probability)
    return total


def process_case(spec, impact_workers=4):
    label, sigma, na = spec
    case, derivative = paths(*spec)
    for path in (case / 'model.npz', case / 'model_metadata.json', derivative):
        local(path)
        if not path.is_file():
            raise FileNotFoundError(f'{label}: missing {path.relative_to(ROOT)}')
    model_hash, derivative_hash = sha(case / 'model.npz'), sha(derivative)
    result_file = OUT / 'metrics_cases' / f'{label}.json'
    method_id = 'exact_saved_model_first_crossing_0p001_to_10_v1'
    if result_file.is_file():
        cached = json.loads(result_file.read_text())
        if (cached.get('source_model_sha256') == model_hash and cached.get('derivatives_sha256') == derivative_hash
                and cached.get('threshold_method') == method_id):
            return cached
    model = NoiseModel.load(case)
    baseline = NoiseModel.load(BASE)
    cache = json.loads(derivative.read_text())
    source = local(cache.get('case', cache.get('source_case', '')))
    if source != case.resolve() or cache.get('model_sha256', cache.get('source_model_sha256')) != model_hash:
        raise ValueError(f'{label}: derivative belongs to a different saved model')
    if not set(range(1, 5)).issubset(cache.get('computed_orders', [])):
        raise ValueError(f'{label}: missing computed knot derivatives C1-C4')
    if model.na != na or abs(model.sd - sigma) > 1e-15:
        raise ValueError(f'{label}: incorrect grid or noise parameter')
    if not np.array_equal(model.a, double_exponential_grid(0., 4000., na)):
        raise ValueError(f'{label}: grid is not the exact plain double-exponential grid')
    for key in ('beta', 'beta_weights', 'P', 'pz', 'eps', 'q', 'base'):
        if not np.array_equal(getattr(model, key), getattr(baseline, key)):
            raise ValueError(f'{label}: {key} does not match the frozen baseline calibration')
    for key in ('r', 'transfer', 'annual_gdp'):
        if getattr(model, key) != getattr(baseline, key):
            raise ValueError(f'{label}: {key} does not match the frozen baseline calibration')
    bn = np.asarray([100 / model.annual_gdp * (model.annual_gdp / 100)**n * float(cache['knot'][f'C{n}']) / math.factorial(n)
                     for n in range(1, 5)])

    evaluate = model.impact
    backend = 'household_model.NoiseModel.impact'
    try:
        from saved_model_impact import CompiledSavedImpactEvaluator
    except ImportError:
        pass
    else:
        evaluate = CompiledSavedImpactEvaluator(case, workers=impact_workers)
        atexit.register(evaluate.close)
        backend = 'saved_model_impact.CompiledSavedImpactEvaluator'
    impact_sources = {name: sha(ROOT / 'code' / name) for name in ('saved_model_impact.py', 'integration_compiled.py', 'integration.py', 'household_model.py')}
    audit_file = OUT / 'metrics_cases' / f'{label}_impact_audit.json'
    checks = []
    if audit_file.is_file():
        audit = json.loads(audit_file.read_text())
        if audit.get('source_model_sha256') == model_hash and audit.get('integrator_sources_sha256') == impact_sources:
            candidates = audit.get('checks', [])
            if ([v.get('delta_model') for v in candidates] == [0., .01, .04, .4]
                    and all(math.isfinite(v['absolute_gap']) and v['absolute_gap'] <= 2e-12 * max(1, abs(v['original'])) for v in candidates)):
                checks = candidates
    if not checks:
        for shock in (0., .01, .04, .4):
            print(f'[Table C1] {label}: original impact audit at delta={shock:g}', flush=True)
            original, fast = model.impact(shock), float(evaluate(shock))
            gap = abs(original - fast)
            if gap > 2e-12 * max(1, abs(original)):
                raise ValueError(f'{label}: impact evaluator differs from original by {gap}')
            checks.append(dict(delta_model=shock, original=original, evaluated=fast, absolute_gap=gap))
        atomic_json(audit_file, dict(source_model_sha256=model_hash, integrator_sources_sha256=impact_sources, checks=checks))
    c0 = float(evaluate(0.))
    samples = {0.: 0.}
    evaluations_file = OUT / 'metrics_cases' / f'{label}_samples.json'
    if evaluations_file.is_file():
        old = json.loads(evaluations_file.read_text())
        if old.get('source_model_sha256') == model_hash:
            samples.update({float(k): float(v) for k, v in old['nonlinear_percent_gdp'].items()})

    def nonlinear(s):
        key = float(s)
        if key not in samples:
            samples[key] = 100 / model.annual_gdp * (float(evaluate(model.annual_gdp * key / 100)) - c0)
        return samples[key]

    def save_samples():
        atomic_json(evaluations_file, dict(source_model_sha256=model_hash, evaluator=backend,
                    nonlinear_percent_gdp={format(k, '.17g'): v for k, v in sorted(samples.items())}))

    result = dict(case_label=label, sigma_N=sigma, n_a=na, constrained_share=constrained_share(model),
                  model_case=str(case.relative_to(ROOT)), derivatives_file=str(derivative.relative_to(ROOT)),
                  source_model_sha256=model_hash, derivatives_sha256=derivative_hash,
                  method='knot', grid_rule='double_exponential', threshold_method=method_id,
                  threshold_search_min_pct=MIN_PCT, threshold_search_max_pct=MAX_PCT,
                  evaluator=backend, evaluator_checks=checks)
    for s, field in ((.25, 'lnl_0p25'), (1., 'lnl_1'), (10., 'lnl_10')):
        result[field] = float(bn[0] * s / nonlinear(s))

    grid = set(np.geomspace(MIN_PCT, MAX_PCT, 65).tolist())
    grid.update((.25, 1., 10.))
    for n in (2, 3, 4):
        for root in np.polynomial.polynomial.polyroots(bn[1:n]):
            if abs(root.imag) < 1e-10 and MIN_PCT < root.real < MAX_PCT:
                for factor in (.9999, 1., 1.0001):
                    grid.add(float(root.real * factor))
    grid = sorted(s for s in grid if MIN_PCT <= s <= MAX_PCT)
    for i, s in enumerate(grid):
        nonlinear(s)
        if i % 12 == 0:
            save_samples()

    for n in (2, 3, 4):
        def difference(s):
            nl = nonlinear(s)
            linear = bn[0] * s
            approx = sum(bn[k - 1] * s**k for k in range(1, n + 1))
            return abs(approx - nl) - abs(linear - nl)
        prior, threshold = grid[0], None
        if difference(prior) > 5e-12:
            raise ValueError(f'{label}: order {n} is already less accurate at the lower search bound; widen search')
        for s in grid[1:]:
            if difference(s) > 5e-12:
                threshold = (float(prior) if difference(prior) >= 0
                             else float(brentq(difference, prior, s, xtol=2e-9, rtol=1e-10)))
                break
            prior = s
        result[f'linear_better_above_T{n}'] = threshold
        result[f'threshold_status_T{n}'] = 'crossing' if threshold is not None else 'no_crossing'
    save_samples()
    result['nonlinear_evaluations'] = len(samples)
    result['created_utc'] = datetime.now(timezone.utc).isoformat()
    atomic_json(result_file, result)
    if hasattr(evaluate, 'close'):
        evaluate.close()
    print(f'[Table C1] {label}: ready; thresholds ' + str([result[f'linear_better_above_T{n}'] for n in (2, 3, 4)]), flush=True)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cases', nargs='+', choices=[x[0] for x in CASES])
    parser.add_argument('--workers', type=int, default=3)
    parser.add_argument('--impact-workers', type=int, default=4, help='Independent income-state integration workers per model')
    parser.add_argument('--allow-incomplete', action='store_true')
    args = parser.parse_args()
    requested = [x for x in CASES if not args.cases or x[0] in args.cases]
    status = dict(run_root=str(ROOT), complete=False, cases=[])
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        pending = {pool.submit(process_case, spec, args.impact_workers): spec[0] for spec in requested}
        for future in as_completed(pending):
            label = pending[future]
            try:
                future.result()
                status['cases'].append(dict(case=label, status='ready'))
            except Exception as exc:
                status['cases'].append(dict(case=label, status='missing', reason=str(exc)))
                print(f'[Table C1] {label}: {exc}', flush=True)
    rows = []
    for label, sigma, na in CASES:
        result_file = OUT / 'metrics_cases' / f'{label}.json'
        if result_file.is_file():
            row = json.loads(result_file.read_text())
            case, derivatives = paths(label, sigma, na)
            if (case / 'model.npz').is_file() and derivatives.is_file() and row['source_model_sha256'] == sha(case / 'model.npz') and row['derivatives_sha256'] == sha(derivatives):
                rows.append(row)
    fields = ['case_label', 'sigma_N', 'n_a', 'constrained_share', 'lnl_0p25', 'lnl_1', 'lnl_10',
              'linear_better_above_T2', 'linear_better_above_T3', 'linear_better_above_T4',
              'threshold_status_T2', 'threshold_status_T3', 'threshold_status_T4',
              'threshold_search_min_pct', 'threshold_search_max_pct', 'threshold_method',
              'model_case', 'derivatives_file', 'source_model_sha256', 'derivatives_sha256', 'method', 'grid_rule']
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / 'table_c1_metrics.csv').open('w', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction='ignore')
        writer.writeheader()
        writer.writerows(rows)
    status['ready_rows'] = len(rows)
    status['required_rows'] = len(CASES)
    status['complete'] = len(rows) == len(CASES) and all(x['status'] == 'ready' for x in status['cases'])
    atomic_json(OUT / 'c1_status.json', status)
    print(f'Table C1 metrics: {len(rows)}/{len(CASES)} rows', flush=True)
    return 0 if status['complete'] or args.allow_incomplete else 1


if __name__ == '__main__':
    raise SystemExit(main())
