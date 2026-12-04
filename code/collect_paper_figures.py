# Copies the PDFs into `figures/` under the paper's numbering.
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import shutil
from datetime import datetime, timezone
from pathlib import Path

from pipeline_layers import SELECTIONS

ROOT = Path(__file__).resolve().parents[1]


def local(path):
    path = (ROOT / path).resolve()
    if not path.is_relative_to(ROOT.resolve()):
        raise ValueError(f'Figure input outside this run: {path}')
    return path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--map', default='inputs/current_paper_figure_map.csv')
    parser.add_argument('--out', default='figures')
    parser.add_argument('--report-dir', default='output/current_paper_figures')
    parser.add_argument('--manifest-name', default='collection_manifest.json')
    parser.add_argument('--flat', action='store_true', help='Compatibility flag; flat filenames are the default')
    parser.add_argument('--preserve-tree', action='store_true')
    parser.add_argument('--allow-incomplete', action='store_true', help='Copy available files while retaining a failed completeness report')
    parser.add_argument('--layer', choices=SELECTIONS, default='all',
                        help="'main' (every main layer) or one layer (column layer of the map)")
    args = parser.parse_args()
    map_file = local(args.map)
    out = local(args.out)
    contract = list(csv.DictReader(map_file.open(newline='', encoding='utf-8-sig')))
    rows = [r for r in contract if args.layer == 'all'
            or (r['layer'] != 'appendix' if args.layer == 'main' else r['layer'] == args.layer)]
    report = dict(run_root=str(ROOT), created_utc=datetime.now(timezone.utc).isoformat(), layer=args.layer,
                  map=str(map_file.relative_to(ROOT)), expected_assets=len(rows), files=[], missing=[])
    gates = []
    checks = []
    layers = {r['layer'] for r in rows}
    if 'fourth_order' in layers:
        checks.append(('fig4_orders/source_manifest.json', 'fourth_order_pending'))
    if 'appendix' in layers:
        checks.append(('current_paper_figures/preparation_status.json', 'complete'))
    for name, key in checks:
        status_file = ROOT / 'output' / name
        if status_file.is_file():
            status = json.loads(status_file.read_text())
            if (key == 'fourth_order_pending' and status.get(key, True)) or (key == 'complete' and not status.get(key, False)):
                gates.append(name)
        else:
            gates.append(name)
    report['pending_input_reports'] = gates
    seen = set()
    for row in rows:
        source = local(row['generated'])
        filename = Path(row['paper_file']).name
        if filename in seen:
            raise ValueError(f'Flat figure filename collision: {filename}')
        seen.add(filename)
        if not source.is_file() or source.stat().st_size == 0:
            report['missing'].append(row)
            continue
        if source.suffix.lower() == '.pdf' and not source.read_bytes().startswith(b'%PDF-'):
            raise ValueError(f'Invalid PDF output: {source}')
        destination = out / (row['paper_file'] if args.preserve_tree else filename)
        report['files'].append(dict(figure=row['figure'], filename=filename,
                                    source=str(source.relative_to(ROOT)), destination=str(destination.relative_to(ROOT)),
                                    sha256=hashlib.sha256(source.read_bytes()).hexdigest()))
    report['complete'] = not report['missing'] and not gates and len(report['files']) == len(rows)
    if report['complete'] or args.allow_incomplete:
        for entry in report['files']:
            destination = ROOT / entry['destination']
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(ROOT / entry['source'], destination)
    report_dir = local(args.report_dir)
    report_dir.mkdir(parents=True, exist_ok=True)
    suffix = '' if args.layer == 'all' else '_' + args.layer
    (report_dir / f'collection_status{suffix}.json').write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
    if report['complete'] or args.allow_incomplete:
        out.mkdir(parents=True, exist_ok=True)
        manifest = report
        previous = out / args.manifest_name
        if args.layer != 'all' and previous.is_file():
            old = json.loads(previous.read_text())
            if old.get('run_root') == report['run_root']:
                mine = {e['filename'] for e in report['files']}
                files = [e for e in old.get('files', []) if e['filename'] not in mine] + report['files']
                order = {Path(r['paper_file']).name: i for i, r in enumerate(contract)}
                files.sort(key=lambda e: order.get(e['filename'], len(order)))
                manifest = dict(report, layer='all' if len(files) == len(contract) else args.layer,
                                expected_assets=len(contract), files=files,
                                complete=len(files) == len(contract))
        (out / args.manifest_name).write_text(json.dumps(manifest, indent=2) + '\n', encoding='utf-8')
    print(f"Paper ({args.layer}): {len(report['files'])}/{len(rows)} generated assets; complete={report['complete']}")
    for row in report['missing']:
        print(f"MISSING {row['figure']}: {row['generated']}")
    for gate in gates:
        print(f'PENDING INPUTS: output/{gate}')
    return 0 if report['complete'] or args.allow_incomplete else 1


if __name__ == '__main__':
    raise SystemExit(main())
