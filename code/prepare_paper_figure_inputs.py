# Assembles the inputs of every figure from this run's results.
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from pipeline_layers import SELECTIONS, conversion_layers

ROOT = Path(__file__).resolve().parents[1]
CODE = ROOT / 'code'
OUT = ROOT / 'output/current_paper_figures'


def inside(path):
    path = Path(path).resolve()
    if not path.is_relative_to(ROOT.resolve()):
        raise ValueError(f'Input outside this run: {path}')
    return path


def fingerprint(path):
    path = inside(path)
    return dict(path=str(path.relative_to(ROOT)), sha256=hashlib.sha256(path.read_bytes()).hexdigest())


def pe_targeting(bridge):
    case_meta = json.loads((bridge.CASE / 'metadata.json').read_text())
    gdp = float(case_meta.get('annual_gdp', case_meta.get('annual_gdp_model', 4.0)))
    if gdp != 4.0:
        raise ValueError(f'Unexpected baseline annual GDP: {gdp}')
    response = bridge.REVIEW / 'targeting_responses.csv'
    metadata = bridge.REVIEW / 'targeting_metadata.json'
    r = pd.read_csv(response)
    r = r[r.shock_pct > 0].reset_index(drop=True)
    info = {round(float(v['recipient_share']), 10): v for v in json.loads(metadata.read_text())['recipients']}
    out = pd.DataFrame(dict(size_pct=r.shock_pct / 100, transfer0=gdp * r.shock_pct / 100))
    out['impact_c0_lin'] = r.linear * gdp / 100
    out['impact_c0_nl'] = r.nonlinear * gdp / 100
    out['impact_c0_share_annual_gdp_lin'] = r.linear / 100
    out['impact_c0_share_annual_gdp_nl'] = r.nonlinear / 100
    out['impact_mpc_lin'] = out.impact_c0_lin / out.transfer0
    out['impact_mpc_nl'] = out.impact_c0_nl / out.transfer0
    out['recipient_share'] = r.recipient_share
    out['recipient_share_pct'] = (100 * r.recipient_share).round(8)
    out['recipient_mass'] = [info[round(s, 10)]['actual_recipient_mass'] for s in r.recipient_share]
    out['recipient_cutoff_income'] = [info[round(s, 10)]['income_cutoff'] for s in r.recipient_share]
    out = out.astype({'recipient_cutoff_income': float})
    meta = out.drop_duplicates('recipient_share')[['recipient_share', 'recipient_mass', 'recipient_cutoff_income']]
    bridge.write_csv(out, bridge.TARGET / 'pe_targeting_share_comparison.csv')
    bridge.write_csv(meta.sort_values('recipient_share', ascending=False), bridge.TARGET / 'pe_targeting_share_metadata.csv')
    return [fingerprint(response), fingerprint(metadata), fingerprint(bridge.CASE / 'metadata.json')]


def relocate_runtime_sources(canonical):
    changed = []
    for path in canonical.rglob('*.csv'):
        header = pd.read_csv(path, nrows=0).columns
        if 'source_case' not in header:
            continue
        frame = pd.read_csv(path)
        replacements = []
        for raw in frame.source_case:
            text = str(raw).replace('\\', '/')
            if text.lower() in ('nan', ''):
                raise ValueError(f'Empty source_case in {path.relative_to(ROOT)}')
            candidate = Path(text)
            if not candidate.is_absolute():
                candidate = ROOT / candidate
            if not candidate.resolve().is_relative_to(ROOT.resolve()):
                marker = '/' + ROOT.name.casefold() + '/'
                pos = text.lower().find(marker)
                if pos < 0:
                    raise ValueError(f'Nonlocal runtime source in {path}: {raw}')
                candidate = ROOT / text[pos + len(marker):]
            candidate = inside(candidate)
            if not candidate.exists():
                raise FileNotFoundError(f'Runtime source is missing: {candidate}')
            replacements.append(str(candidate))
        if replacements != frame.source_case.astype(str).tolist():
            frame['source_case'] = replacements
            frame.to_csv(path, index=False)
            changed.append(str(path.relative_to(ROOT)))
    return changed


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--allow-incomplete', action='store_true')
    ap.add_argument('--layer', choices=SELECTIONS, default='all',
                    help='prepare the inputs of the layers up to this one (default: all)')
    args = ap.parse_args()
    layers = conversion_layers(args.layer, ROOT)
    import build_matlab_root as bridge
    import build_matlab_root_ge as ge
    import export_other_shocks_grid as shocks
    report = dict(run_root=str(ROOT), created_utc=datetime.now(timezone.utc).isoformat(),
                  layer=args.layer, layers=list(layers), numerical_solves=False, tasks=[], sources=[])

    def task(name, function):
        try:
            result = function()
            report['tasks'].append(dict(task=name, status='ready', details=result))
            print(f'[figure inputs] {name}: ready', flush=True)
        except Exception as exc:
            report['tasks'].append(dict(task=name, status='missing', reason=str(exc)))
            print(f'[figure inputs] {name}: MISSING: {exc}', flush=True)

    required = bridge.required_files(layers)
    core = [rel for rel in required if rel.startswith('PE/')]
    def check_core():
        missing = [rel for rel in core if not (bridge.OUT / rel).is_file()]
        if missing:
            raise FileNotFoundError('Run build_matlab_root.py for missing core inputs: ' + ', '.join(missing))
        for rel in core:
            cols = pd.read_csv(bridge.OUT / rel, nrows=0).columns
            absent = set(required[rel]) - set(cols)
            if absent:
                raise ValueError(f'{rel}: missing columns {sorted(absent)}')
        return [fingerprint(bridge.OUT / rel) for rel in core]
    task('saved PE core', check_core)
    task('PE targeting', lambda: pe_targeting(bridge))

    def combined_targeting():
        from household_model import NoiseModel
        target, meta, share, provenance = bridge.build_targeting(NoiseModel.load(bridge.CASE))
        if len(share) != 10 or share.ge_lnl_10.isna().any():
            raise ValueError('All ten exact GE recipient shares are required; interpolation is not permitted')
        bridge.write_csv(target, bridge.TARGET / 'pe_targeting_share_comparison.csv')
        bridge.write_csv(meta, bridge.TARGET / 'pe_targeting_share_metadata.csv')
        bridge.write_csv(share, bridge.TARGET / 'targeting_lnl_by_recipient_share.csv')
        return dict(provenance=provenance, source=fingerprint(bridge.REVISED_TARGETING / 'targeting_lnl_by_recipient_share.csv'))
    if 'targeting_share' in layers:
        task('ten recipient shares', combined_targeting)

    def arrivals():
        frame, provenance = bridge.build_arrivals()
        bridge.write_csv(frame, bridge.ARR_OUT / 'lambda_lnl_grid.csv')
        return provenance
    if 'scenarios' in layers:
        task('arrival-rate panels', arrivals)
    task('GE saved-result conversion', lambda: ge.convert(layers))
    if 'appendix' in layers:
        task('Appendix H shock grids', shocks.main)
    task('runtime source paths', lambda: relocate_runtime_sources(bridge.OUT))

    def finite_differences():
        src = inside(ROOT / 'results/paper_figdata/fd_plateau/derivatives_by_step.csv')
        dst = ROOT / 'output/fd_exact/derivatives_by_step_kv.csv'
        needed = {'object', 'h_annual_gdp', 'fd2_richardson', 'analytic2', 'knot2', 'fd3', 'analytic3', 'knot3'}
        if not needed.issubset(pd.read_csv(src, nrows=0).columns):
            raise ValueError('Saved finite-difference export does not satisfy the renderer schema')
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)
        return fingerprint(src)
    if 'appendix' in layers:
        task('finite-difference figure', finite_differences)
    report['complete'] = all(t['status'] == 'ready' for t in report['tasks'])
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / 'input_preparation_status.json').write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
    return 0 if report['complete'] or args.allow_incomplete else 1


if __name__ == '__main__':
    raise SystemExit(main())
