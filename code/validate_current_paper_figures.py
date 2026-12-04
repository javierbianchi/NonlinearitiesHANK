# Checks every expected figure PDF was produced.
from pathlib import Path
import argparse,csv,hashlib,json,re,sys
import fitz
from pipeline_layers import SELECTIONS
ROOT=Path(__file__).resolve().parents[1]
def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def in_selection(row,selection):
    return selection=='all' or (row['layer']!='appendix' if selection=='main' else row['layer']==selection)
def asset_name(value):
    p=Path(value);return (p.name if p.suffix else p.name+".pdf").casefold()
def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--paper',type=Path,default=None,help='Optional paper main.tex to compare by active bare filename.')
    parser.add_argument('--layer',choices=SELECTIONS,default='all')
    args=parser.parse_args()
    suffix='' if args.layer=='all' else '_'+args.layer
    coverage_file=f'output/paper_figure_coverage{suffix}.json'
    coverage=json.loads((ROOT/coverage_file).read_text())
    for key in ('assets','groups'):
        if isinstance(coverage.get(key),dict):coverage[key]=[coverage[key]]
    with (ROOT/'inputs/current_paper_figure_map.csv').open(newline='',encoding='utf-8-sig') as f:contract=list(csv.DictReader(f))
    issues=[];assets=[]
    if len(contract)!=62 or len({Path(r['paper_file']).name.casefold() for r in contract})!=62:issues.append('Current contract is not exactly 62 unique assets.')
    mapping=[r for r in contract if in_selection(r,args.layer)]
    expected=len(mapping)
    if coverage.get('part','all')!=args.layer:issues.append(f"Coverage report is for {coverage.get('part','all')!r}, not {args.layer!r}.")
    if Path(coverage['run_root']).resolve()!=ROOT:issues.append('Coverage report uses another numerical run root.')
    if coverage.get('mode')!='strict' or not coverage.get('strict_completion_verified'):issues.append('The latest figure invocation did not establish strict completion.')
    if len(coverage.get('assets',[]))!=expected:issues.append(f'Coverage report does not contain {expected} assets.')
    required_failures=[g['name'] for g in coverage.get('groups',[]) if g.get('required_failure')]
    if required_failures:issues.append('Required plot/setup failures: '+', '.join(required_failures))
    status_by_name={Path(a['paper_file']).name.casefold():a for a in coverage.get('assets',[])}
    for row in mapping:
        name=Path(row['paper_file']).name;relative=row['generated'];p=(ROOT/relative).resolve();item={'paper_file':row['paper_file'],'generated':relative,'status':'invalid'}
        try:
            p.relative_to(ROOT)
            assert p.is_file(),'Required producer PDF is missing.'
            prior=status_by_name[name.casefold()]
            assert prior['generated'].replace('\\','/')==relative.replace('\\','/'),'Producer path changed after strict coverage was written.'
            assert prior['status']=='ready' and prior['fresh'],'Coverage did not establish this output fresh and ready.'
            digest=sha(p);assert digest==prior['sha256'],'Producer changed after strict coverage was written.'
            with fitz.open(p) as doc:
                assert len(doc)==1,'Expected a one-page panel or legend PDF.'
                page=doc[0];text=page.get_text();assert not re.search(r'RESULT PENDING|UNAVAILABLE|PLACEHOLDER',text,re.I),'A numerical figure is still a visible missing-result notice.'
                draws=len(page.get_drawings());imgs=len(page.get_images());assert draws or imgs or text.strip(),'PDF has no visible content.'
                assert 0<page.rect.width<5000 and 0<page.rect.height<5000,'Invalid PDF page dimensions.'
                item.update(status='ready',sha256=digest,bytes=p.stat().st_size,page_size_pt=list(page.rect[2:]),drawing_count=draws,image_count=imgs,text_characters=len(text))
        except Exception as err:item['reason']=str(err);issues.append(name+': '+str(err))
        assets.append(item)
    paper_check=None
    if args.paper:
        source=args.paper.read_text(encoding='latin1');source=re.sub(r'(?<!\\)%[^\n]*','',source)
        includes=re.findall(r'\\includegraphics(?:\s*\[[^\]]*\])?\s*\{([^}]+)\}',source)
        actual={asset_name(x) for x in includes};expected_names={asset_name(x['paper_file']) for x in contract}
        paths=re.findall(r'\\graphicspath\{((?:\{[^}]+\})+)\}',source)
        paper_check={'source':str(args.paper),'sha256':sha(args.paper),'active_inclusions':len(includes),'unique_assets':len(actual),'paper_only':sorted(actual-expected_names),'contract_only':sorted(expected_names-actual),'all_bare_filenames':all('/' not in x and '\\' not in x for x in includes),'graphicspath':paths}
        if actual!=expected_names:issues.append('Paper includes and current figure contract differ.')
        if not paper_check['all_bare_filenames'] or paths!=['{figures/}']:issues.append('Paper does not use only bare filenames with one figures graphicspath.')
    report={'run_root':str(ROOT),'layer':args.layer,'complete':not issues,'expected_assets':expected,'ready_assets':sum(a['status']=='ready' for a in assets),'coverage_report':coverage_file,'coverage_started_local':coverage.get('started_local'),'paper_contract':paper_check,'required_group_failures':required_failures,'optional_group_errors':[g for g in coverage.get('groups',[]) if g.get('status')=='optional_tail_failed'],'issues':issues,'assets':assets}
    target=ROOT/f'output/current_paper_final_validation{suffix}.json';target.write_text(json.dumps(report,indent=2),encoding='utf-8')
    print(json.dumps({k:v for k,v in report.items() if k not in ['assets','optional_group_errors']},indent=2))
    print('Validation report:',target)
    return 0 if not issues else 1
if __name__=='__main__':sys.exit(main())
