# Runs several GE cases with `run_ge_paper.py` (closures, targeting by recipient share, other shocks).
from __future__ import annotations
import argparse,json,re,time,traceback
from pathlib import Path
import numpy as np
from run_ge_paper import GePaperRunner,WORK,REVIEW,DEFAULT_ROOT,CURVE_SIZES,atomic_json as _atomic_json


def atomic_json(path,value):
    for attempt in range(200):
        try:return _atomic_json(path,value)
        except PermissionError:
            if not attempt:print('[campaign status retry]',path,flush=True)
            if attempt==199:raise
            time.sleep(.1)


def main():
    p=argparse.ArgumentParser(description="")
    p.add_argument('--lane',choices=['targeting','affine','other'],required=True)
    p.add_argument('--workers',type=int,default=8)
    p.add_argument('--root',type=Path,default=DEFAULT_ROOT)
    p.add_argument('--wait-for',type=Path)
    p.add_argument('--omit-other-shocks',action='store_true',help='Mixed lane excludes H.1, which must then have a separate exclusive owner.')
    p.add_argument('--scenario-ids',nargs='+',help='Exact closure IDs owned by this lane; replaces the mixed default list or prepends closures to the other-shock lane.')
    p.add_argument('--progress-name',help='Separate scheduling-status filename stem for a resumed exclusive lane.')
    p.add_argument('--tasks',nargs='+',help='Run only these tasks of the lane (by task name).')
    a=p.parse_args()
    progress_name=a.progress_name or a.lane
    if not re.fullmatch(r'[A-Za-z0-9_]+',progress_name):p.error('Invalid progress-name')
    status=a.root/f'GE/campaign_{progress_name}.json'
    if a.wait_for:
        print('[campaign wait]',a.wait_for,flush=True)
        while not a.wait_for.exists():time.sleep(15)
    runner=GePaperRunner(a.root,WORK/'results/na800/sd0.005',workers=a.workers,broyden=False)
    specs={s['id']:s for s in json.loads((REVIEW/'ge_scenario_plan.json').read_text())['scenarios']}
    if a.scenario_ids and (a.lane=='targeting' or any(name not in specs for name in a.scenario_ids)):
        p.error('--scenario-ids requires valid GE closure IDs and an affine/other lane')
    tasks=[]
    if a.lane=='targeting':
        tasks=[('targeted_bottom50',lambda:runner.targeted(specs['ge1_baseline'],[.5],CURVE_SIZES,adaptive=True)),
            ('targeted_bottom20',lambda:runner.targeted(specs['ge1_baseline'],[.2],CURVE_SIZES,adaptive=True)),
            ('targeted_everyone',lambda:runner.targeted(specs['ge1_baseline'],[1.],CURVE_SIZES)),
            ('recipient_share_1pct',lambda:runner.recipient_shares(specs['ge1_baseline'])),
            ('contractions_expansions',lambda:runner.contractions(specs['ge1_baseline'],[-.035,-.025,-.015,-.01,-.005,-.001,.001,.005,.01,.015,.025,.035]))]
    elif a.lane=='affine':
        scenario_ids=a.scenario_ids or ['ge9_stickyp_hh','ge7_flex_hh','ge2_fixedr','ge3_tightrule','ge4_nominal','ge8_stickyp_union','ge6_flex_union']
        for name in scenario_ids:
            tasks.append((name,lambda name=name:runner.scenario(specs[name],CURVE_SIZES,adaptive=name=='ge7_flex_hh')))
        if not a.omit_other_shocks:
            for shock in ['monetary','tfp','beta','tau']:
                tasks.append((shock,lambda shock=shock:runner.other(shock,[.001,.005,.01,.02,.03,.04,.05])))
    elif a.lane=='other':
        for name in a.scenario_ids or []:
            tasks.append((name,lambda name=name:runner.scenario(specs[name],CURVE_SIZES,adaptive=name=='ge7_flex_hh')))
        for shock in ['monetary','tfp','beta','tau']:
            tasks.append((shock,lambda shock=shock:runner.other(shock,[.001,.005,.01,.02,.03,.04,.05])))
    if a.tasks:
        unknown=sorted(set(a.tasks)-{name for name,_ in tasks})
        if unknown:p.error(f'Unknown task(s) for lane {a.lane}: {", ".join(unknown)}')
        tasks=[(name,fn) for name,fn in tasks if name in a.tasks]
    report=dict(lane=a.lane,progress_name=progress_name,workers=a.workers,started=time.time(),completed=[],errors=[],
        initial_transfer_sizes=CURVE_SIZES,horizon=200,all_results_are_new_nonlinear_solves=True,
        omit_other_shocks=bool(a.omit_other_shocks),scheduled_tasks=[name for name,_ in tasks])
    for name,fn in tasks:
        report['active']=name;atomic_json(status,report)
        print('[campaign task]',a.lane,name,flush=True)
        try:
            result=fn();report['completed'].append(dict(task=name,rows=len(result),finished=time.time()))
        except Exception as exc:
            report['errors'].append(dict(task=name,error=str(exc),traceback=traceback.format_exc()))
            print('[campaign error]',name,str(exc),flush=True)
        atomic_json(status,report)
    report['active']=None;report['finished']=time.time();report['all_passed']=not report['errors'];atomic_json(status,report)
    print('[campaign done]',a.lane,report['all_passed'],flush=True)
    return 0 if report['all_passed'] else 1


if __name__=='__main__':raise SystemExit(main())
