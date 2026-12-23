"""P1S operator entry. Use status first. An empty RUN can be built in a single tmux session."""
import os,sys,json,shutil,fcntl,subprocess as sp
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
HERE=Path(__file__).resolve().parent
D=Path(os.environ['RUN']).resolve()/'p1s'
def sessions():
    if not shutil.which('tmux'):return []
    result=sp.run(['tmux','list-sessions','-F','#{session_name}'],text=True,capture_output=True)
    return sorted(s for s in result.stdout.splitlines()if s.startswith('as-p1s'))
def status():
    print('tmux',sessions())
    state=D/'state';active=D/'acquisition'/'state'
    value=lambda p:json.loads(p.read_text())
    for name,path in [('core',state),('acquisition',active)]:
        print(name,'stage receipts',[k.stem for k in sorted(path.glob('*.json'))if '_24_'not in k.stem])
    print('individual tmux failures (check replacements)',{p.stem:p.read_text().strip()for p in sorted(state.glob('*.rc'))if p.read_text().strip()!='0'})
    print('complete files (not a signature audit)',len(list((D/'models').glob('*_24_*.json'))),
         'of 29; forecasts',len(list((D/'pred').glob('*/signed.json'))),'acquisition',len(list(active.glob('*_24_*.json'))),'of 15')
    failed=[]
    for p in sorted((D/'logs').glob('*_24_*.log')):
        if (D/'models'/p.with_suffix('.json').name).exists():continue
        last=p.read_text().splitlines()
        if last:print(p.stem,last[-1][:140])
        exit=state/p.with_suffix('.json').name
        if exit.exists()and value(exit)['rc']!=0:failed.append(p.stem)
    print('unsigned failed jobs',failed)
    for p in (D/'reports'/'early.json',D/'acquisition'/'reports'/'first.json'):
        if p.exists():
            r=value(p)
            if 'positive'in r:print('acquisition',r['positive'],'/12')
            else:
                e=r['results']
                print('motion',e['motion_positive'],'/72 exact',e['matched'],'decision',e['risk_positive'],'/52 locked',e['check']['all_seeds_check'])
def run(script,*args,threads=1):
    command=[sys.executable,'-Bu',str(HERE/('p1s_'+script+'.py')),*map(str,args)]
    print('START',script,*args,flush=True)
    sp.run(command,check=True,env=dict(os.environ,OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',OMP_NUM_THREADS=str(threads)))
def group(*cmds):
    with ThreadPoolExecutor(len(cmds))as pool:
        pending=[pool.submit(run,*c)for c in cmds]
        for job in pending:job.result()
def data():
    run('data',threads=22)
    group(('fit','base'),('fit','bend'))
    run('world');run('ident')
def train():
    import p1s_queue as q
    for name,level in sorted({(s[0],s[1])for s in q.jobs()}):
        if (D/'reports'/f'pilot_{name}_{level}.json').exists():q.pilot(name,level)
        else:run('train','smoke',name,level)
    run('queue')
def evaluate():
    run('predict');run('score')
    group(('directions',),('audit',))
def acquisition():
    run('acqdata',threads=18);run('acqworld');run('active');run('paid')
def verify():
    import p1s_paid as a,p1s_score as s
    co=a.co;co.verify();read=a.read;tr=s.tr
    trained=read(D/'state'/'trained.json')
    frozen=read(D/'state'/'forecast.json')
    scored=read(D/'state'/'scored.json')
    assert trained['source']==s.q.signature()and frozen['source']==s.pred.sign()and scored['code']==s.sign()
    for spec in s.q.jobs():
        k=tr.key(spec)
        assert trained['models'][k]==tr.receipt(spec)['sha']
        assert read(D/'state'/(k+'.json'))['rc']==0
        assert frozen['models'][k]==co.sha(s.pred.signed(spec))
        assert all(co.sha(s.pred.path(spec,key))==v for key,v in s.pred.cert(spec)['paths'].items())
    for mode in s.NAMES:
        s.validate(mode)
        assert scored['files'][mode]==co.sha(s.rec_file(mode))
    assert s.comparisons()==read(s.R/'early.json')['results']
    assert read(s.R/'audit.json')['input']==co.sha(s.R/'early.json')
    assert read(s.R/'directions.json')['source'][1:]==s.sign()
    active=read(a.R/'state'/'acted.json')
    assert active['source']==a.z.sign()
    for spec in a.z.specs():
        a.validate(spec)
        assert active['files'][tr.key(spec)]==co.sha(a.receipt(spec))
        for tag in a.raw.ROOTS:
            assert a.signed_inputs(spec,tag)
            a.predictions(spec,tag)
    final=read(a.R/'reports'/'full.json')
    assert final['code']==a.sign()and read(a.R/'state'/'scored.json')['results']==co.sha(a.R/'reports'/'full.json')
    assert all(co.sha(a.R/'label'/(k+'.npz'))==v for k,v in final['labels'].items())
    print('VERIFIED',len(s.q.jobs()),len(s.NAMES),len(a.z.specs()),flush=True)
def main(action):
    if action=='status':status();return
    if action=='verify':verify();return
    steps=dict(data=data,train=train,evaluate=evaluate,acquisition=acquisition)
    if action not in (*steps,'all'):raise SystemExit('status | data | train | evaluate | acquisition | verify | all')
    running=[s for s in sessions()if s!='as-p1srun']
    if running:raise RuntimeError(('Check existing stage sessions first',running))
    (D/'state').mkdir(exist_ok=True,parents=True)
    with (D/'state'/'run.lock').open('a')as guard:
        fcntl.flock(guard,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if action in steps:return steps[action]()
        for step in steps.values():step()
        verify()
if __name__=='__main__':main(sys.argv[1]if len(sys.argv)>1 else 'status')
