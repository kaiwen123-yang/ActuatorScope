"""D57 offline queue. File signatures gate resume. No wall clock deadline."""
from pathlib import Path
import concurrent.futures as cf
import subprocess as sp
import sys,json,time,os,fcntl,shutil,datetime
import p1_data as p
H=p.HOME
GROUPS=('signed','plain','wrong','gru','mlp','raw','mse','noalign','nomemory')
HERE=Path(__file__).resolve().parent
def printstamp(*args):
    print(datetime.datetime.now().astimezone().isoformat(timespec='seconds'),*args,flush=True)
def run(name,script,*args):
    log=H/'logs'/(name+'.log')
    printstamp('BEGIN',name)
    with log.open('a')as stream:
        r=sp.run([sys.executable,'-Bu',str(HERE/script),*map(str,args)],stdout=stream,stderr=sp.STDOUT)
    p.safe_json(H/'state'/(name+'.json'),dict(name=name,args=args,rc=r.returncode,script=p.hashfile(HERE/script)))
    printstamp('DONE',name,r.returncode)
    if r.returncode:raise RuntimeError('failed '+name+' see '+log.name)
def fit():
    # GPU lane count uses available VRAM, not the nominal size of the board.
    available=int(sp.check_output(['nvidia-smi','--query-gpu=memory.free','--format=csv,noheader,nounits']).decode().splitlines()[0])
    slots=min(6,int(os.getenv('P1_GPU_JOBS','6')),available//11264)
    p.check(slots>0 and shutil.disk_usage(H).free>2**31,'resources')
    printstamp('gpu lanes',slots,'free MiB',available)
    todo=[(k,s) for k in GROUPS for s in p.SEEDS]
    with cf.ThreadPoolExecutor(slots) as pool:
        jobs=[pool.submit(run,k+'_'+str(s),'p1_net.py',s,k) for k,s in todo]
        for j in cf.as_completed(jobs):j.result()
    rows=[]
    for k,s in todo:
        f=H/'models'/f'{k}_{s}.json'
        m=json.loads(f.read_text())
        p.check(m['sha']==p.hashfile(f.with_suffix('.pt')) and
                m['signature']['code']==[*p.sources(),p.hashfile(HERE/'p1_net.py')],'net signature')
        rows.append(m)
    p.safe_json(H/'state'/'trained.json',dict(models=rows,workers=slots,versions=p.sources()))
    printstamp('ALL TRAINED',len(rows))
def main(stage):
    guard=open(H/'state'/'run.lock','a')
    fcntl.flock(guard,fcntl.LOCK_EX|fcntl.LOCK_NB)
    p.co.verify()
    if stage in ('all','data'):
        run('checks','p1_check.py')
        run('inputs','p1_data.py',*p.SPLITS,*p.STRESS)
    if stage in ('all','fit'):
        for tag in (*p.SPLITS,*p.STRESS):
            assert json.loads(p.manifest(tag).read_text())['spec']==p.signature(tag)
        run('smoke','p1_net.py','smoke')
        fit()
    if stage in ('all','score'):
        run('score','p1_score.py','all')
if __name__=='__main__':
    p.check(sys.argv[1] in ('all','data','fit','score'),'stage')
    main(sys.argv[1])
