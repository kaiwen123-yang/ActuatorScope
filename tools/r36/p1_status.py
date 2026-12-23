"""Fast, read-only D57 status across the three P1 queues. No training imports or GPU allocation."""
import sys,os,json,subprocess as sp,shutil,time
from pathlib import Path
ROOT=Path(os.environ['RUN']).resolve()
BATCH={'p1s':(29,29,15),'p1t':(22,28,18),'p1u':(12,18,0)}
REPLACED={'p1smaintable':'p1smaintable2','p1slegacy':'p1slegacy2','p1sscore':'p1sscore2',
    'p1tscore':'p1tscore3','p1tscore2':'p1tscore3','p1uroots':'p1uroots2','p1upack':'p1upack2','p1uscoretest':'p1uscoretest2'}
def read(f):return json.loads(f.read_text())
def sessions():
    if not shutil.which('tmux'):return []
    r=sp.run(['tmux','list-sessions','-F','#{session_name}'],capture_output=True,text=True)
    return sorted(k for k in r.stdout.splitlines()if k.startswith(('as-p1s','as-p1t','as-p1u')))
def latest(f):
    if not f.exists():return ''
    with f.open('rb')as stream:
        stream.seek(max(0,f.stat().st_size-4096))
        lines=stream.read().decode('utf-8',errors='replace').splitlines()
    return lines[-1][:180]if lines else ''
def status(group,live):
    d=ROOT/group
    plan,forecasts,active=BATCH[group]
    stage=d/'state';logs=d/'logs';pred=d/('forecasts'if group=='p1t'else'pred')
    models={f.stem:read(f)for f in (d/'models').glob('*.json')if f.with_suffix('.pt').exists()}
    name='receipt.json'if group=='p1t'else'signed.json'
    completed=len(list(pred.glob('*/'+name)))
    units=24 if group=='p1s'else 28 if group=='p1t'else 14
    profiles={p.stem:latest(p)for p in logs.glob(f'*_{units}_*.log')if p.stem not in models}
    failures={}
    for path in sorted(stage.glob('*.rc')):
        if path.read_text().strip()=='0':continue
        next_name=REPLACED.get(path.stem)
        if next_name and (stage/(next_name+'.rc')).is_file()and (stage/(next_name+'.rc')).read_text().strip()=='0':state='replacement complete'
        elif next_name and 'as-'+next_name in live:state='replacement running'
        else:state='inspect log'
        failures[path.stem]=dict(replacement=next_name,status=state)
    meta=dict(weights=len(models),planned=plan,signed_updates=sum(v['steps']for v in models.values()),
        forecast_receipts=completed,expected_forecasts=forecasts,ongoing_or_unfinished=profiles,
        stages=[f.stem for f in sorted(stage.glob('*.json'))if f'_{units}_'not in f.stem],historical_failures=failures,
        sessions=[k for k in live if k.startswith('as-'+group)])
    if active:
        active_stage=d/'acquisition'/'state'
        meta.update(probe_receipts=len(list(active_stage.glob(f'*_{units}_*.json'))),expected_probes=active)
    if group=='p1s':
        e=d/'reports'/'early.json'
        if e.is_file():
            r=read(e)['results']
            meta['primary']={k:r[k]for k in ('motion_positive','risk_positive','matched')}
            meta['primary']['original_gate']=r['check']['all_seeds_check']
    if group=='p1t'and(d/'reports'/'first.json').exists():
        r=read(d/'reports'/'first.json')['results']
        meta['primary']={k:r[k]for k in ('positive','matched','original_gate','strict_gate')}
    if group=='p1u'and(d/'reports'/'primary.json').exists():
        meta['primary']={k:v['pass_groups']for k,v in read(d/'reports'/'primary.json')['results']['goals'].items()}
    return meta
def main():
    live=sessions()
    results={k:status(k,live)for k in BATCH}
    if '--json'in sys.argv:print(json.dumps(results,ensure_ascii=False));return
    print('进度来自文件及回执，完整哈希与数值复核需另行执行。')
    for k,o in results.items():
        print(k.upper(),f"末轮 {o['weights']}/{o['planned']}，已签收批次 {o['signed_updates']}，预报 {o['forecast_receipts']}/{o['expected_forecasts']}",
            f"探测 {o['probe_receipts']}/{o['expected_probes']}"if 'probe_receipts'in o else '')
        if 'primary'in o:print('  判据',o['primary'])
        print('  tmux',' '.join(o['sessions'])or'无')
        for name,v in o['ongoing_or_unfinished'].items():print('  ',name,v)
        for name,v in o['historical_failures'].items():print('  历史非零',name,'->',v['replacement'],v['status'])
if __name__=='__main__':main()
