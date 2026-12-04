# Combines the 10,000-point fourth order with the 800-point nonlinear response and orders 1–3 (Figure 4).
from __future__ import annotations
import argparse
import hashlib
import json
import math
from pathlib import Path
import numpy as np
import pandas as pd

ECONOMIC_ARRAYS = ('beta', 'beta_weights', 'P', 'pz', 'eps', 'q', 'base')

def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def read_model(case):
    with np.load(case / 'model.npz', allow_pickle=False) as data:
        arrays = {k: data[k].copy() for k in ('a',) + ECONOMIC_ARRAYS}
    meta = json.loads((case / 'model_metadata.json').read_text())
    return arrays, meta

def signature(arrays, meta):
    h = hashlib.sha256()
    for name in ECONOMIC_ARRAYS:
        value = np.ascontiguousarray(arrays[name], dtype='<f8')
        h.update(name.encode()); h.update(str(value.shape).encode()); h.update(value.tobytes())
    for name in ('sigma', 'r', 'transfer', 'annual_gdp'):
        h.update(f'{name}={float(meta[name]):.17g}'.encode())
    return h.hexdigest()

def validate_fine(base, base_meta, fine, fine_meta, derivatives):
    if len(base['a']) != 800 or len(fine['a']) != 10000:
        raise ValueError('Expected baseline 800 nodes and fourth-order 10000 nodes.')
    for name in ('sigma', 'r', 'transfer', 'annual_gdp'):
        if not math.isclose(float(base_meta[name]), float(fine_meta[name]), rel_tol=0, abs_tol=1e-14):
            raise ValueError(f'Fourth-order source has a different {name}.')
    if not math.isclose(float(fine_meta['sigma']), .005, rel_tol=0, abs_tol=1e-14):
        raise ValueError('Fourth-order source must use sigma=0.005, not the sigma=0.001 analysis.')
    errors = {}
    for name in ECONOMIC_ARRAYS:
        if base[name].shape != fine[name].shape:
            raise ValueError(f'Different economic input shape: {name}.')
        errors[name] = float(np.max(np.abs(base[name] - fine[name])))
        tolerance = 0 if name in ('beta', 'beta_weights') else 1e-12
        if errors[name] > tolerance:
            raise ValueError(f'Fourth-order calibration/input differs: {name} ({errors[name]:.3g}).')
    from model_setup import double_exponential_grid
    expected = double_exponential_grid(float(base['a'][0]), float(base['a'][-1]), 10000)
    expected[[0, -1]] = base['a'][[0, -1]]
    if not np.allclose(fine['a'], expected, rtol=2e-13, atol=2e-13):
        raise ValueError('Fourth-order grid is not the exact plain double-exponential grid.')
    n = derivatives.get('n_a', derivatives.get('na', 10000))
    sigma = derivatives.get('sd', derivatives.get('sigma', .005))
    if int(n) != 10000 or not math.isclose(float(sigma), .005, abs_tol=1e-14):
        raise ValueError('Derivative metadata does not identify the matched 10000-node case.')
    return errors

def polynomial(coefficients, x, gdp):
    delta = gdp * x / 100
    return 100 / gdp * sum(c * delta**k / math.factorial(k) for k, c in enumerate(coefficients, 1))

def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2), encoding='utf-8')

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--work', type=Path, default=Path(__file__).resolve().parents[1])
    p.add_argument('--allow-pending-fourth', action='store_true')
    args = p.parse_args()
    work = args.work.resolve()
    base_case = work / 'results/na800/sd0.005'
    fine_case = work / 'output/kv_variants/na10000'
    derivative_path = work / 'output/knot_table_kv/na10000/derivatives.json'
    out = work / 'output/fig4_orders'
    base, meta = read_model(base_case)
    if len(base['a']) != 800 or not math.isclose(float(meta['sigma']), .005, abs_tol=1e-14):
        raise ValueError('Baseline must be the sigma=0.005, 800-node model.')
    coefficients = json.loads((base_case / 'metadata.json').read_text())
    coarse = [float(coefficients['C1']), float(coefficients['C2_knot']), float(coefficients['C3_knot'])]
    response = pd.read_csv(base_case / 'impact_responses.csv').sort_values('shock_pct')
    gdp = float(meta['annual_gdp'])
    fingerprint = signature(base, meta)
    common = dict(sigma=float(meta['sigma']), annual_gdp=gdp, economic_inputs_sha256=fingerprint,
                  derivative_method='knot', grid_rule='double_exponential')
    base_info = dict(common, n_a=800, source_case=str(base_case), source_sha256=digest(base_case / 'model.npz'),
                     coefficient_source=str(base_case / 'metadata.json'), coefficients=coarse)
    fine_info = None
    if derivative_path.is_file() and (fine_case / 'model.npz').is_file():
        fine, fine_meta = read_model(fine_case)
        d = json.loads(derivative_path.read_text())
        errors = validate_fine(base, meta, fine, fine_meta, d)
        if 'knot' in d:
            high = [float(d['knot'][f'C{k}']) for k in range(1, 5)]
        elif 'C' in d:
            high = [float(d['C'][str(k)]) for k in range(1, 5)]
        else:
            raise ValueError('Fine derivative file has no explicit knot C1--C4 coefficients.')
        if not np.isfinite(high).all():
            raise ValueError('Nonfinite fourth-order coefficients.')
        fine_info = dict(common, n_a=10000, source_case=str(fine_case), source_sha256=digest(fine_case / 'model.npz'),
                         coefficient_source=str(derivative_path), derivative_sha256=digest(derivative_path),
                         coefficients=high, maximum_economic_input_differences=errors)
    elif not args.allow_pending_fourth:
        raise FileNotFoundError('Matched 10000-node model/derivatives are not ready. Use --allow-pending-fourth only for a labeled partial figure.')
    for panel, xmax in [('full', 10.), ('narrow1', 1.)]:
        x = np.linspace(0, xmax, 401)
        rows = response[response.shock_pct <= xmax + 1e-12]
        series = {'nonlinear': dict(x=rows.shock_pct.tolist(), y=rows.nonlinear.tolist())}
        for degree, name in enumerate(('linear', 'second', 'third'), 1):
            series[name] = dict(x=x.tolist(), y=polynomial(coarse[:degree], x, gdp).tolist())
        write_json(out / f'curves_{panel}.json', dict(panel=panel, meta=base_info, series=series))
        if fine_info:
            write_json(out / 'fourth_na10000' / f'curves_{panel}.json',
                       dict(panel=panel, meta=fine_info,
                            series=dict(fourth=dict(x=x.tolist(), y=polynomial(high, x, gdp).tolist()))))
    write_json(out / 'source_manifest.json', dict(baseline=base_info, fourth=fine_info,
                                                  fourth_order_pending=fine_info is None))
    print(json.dumps(dict(output=str(out), baseline_n_a=800, fourth_n_a=10000,
                          fourth_order_pending=fine_info is None)))

if __name__ == '__main__':
    main()
