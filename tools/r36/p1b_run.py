"""Run the residual comparison, verifying version and success at every join."""
import os,sys,time,json,subprocess as sp,concurrent.futures as cf,fcntl
from pathlib import Path
import p1_data as a,p1b_data as b
H=b.FOLDER;HERE=Path(__file__).resolve().parent
def run(job,script,*args):
    with (H/'logs'/(job+'.log')).open('a')as f:
        code=sp.run([sys.executable,'-Bu',str(HERE/script),*map(str,args)],stdout=f,stderr=sp.STDOUT).returncode
    a.safe_json(H/'state'/(job+'.json'),dict(script=script,signature=a.hashfile(HERE/script),rc=code,args=args))
    print(time.strftime('%F %T'),job,code,flush=True)
    if code:raise RuntimeError('see '+job+'.log')
def fit():
    from p1b_net import MODES,signature,path
    free=int(sp.check_output(['nvidia-smi','--query-gpu=memory.free','--format=csv,noheader,nounits']).decode().splitlines()[0])
    lanes=min(free//11264,6,int(os.getenv('P1_GPU_JOBS','6')))
    assert lanes>0
    print('lanes',lanes,free,flush=True)
    pairs=[(m,s) for m in MODES for s in a.SEEDS]
    with cf.ThreadPoolExecutor(lanes) as pool:
        jobs=[pool.submit(run,f'{m}_{s}','p1b_net.py',m,s) for m,s in pairs]
        for j in cf.as_completed(jobs):j.result()
    receipt=[]
    for m,s in pairs:
        f=path(m,s)
        meta=json.loads(f.with_suffix('.json').read_text())
        assert meta['signature']==signature(m,s) and meta['sha']==a.hashfile(f)
        receipt.append(meta)
    a.safe_json(H/'state'/'trained.json',dict(models=receipt,workers=lanes))
    print('TRAINED',len(receipt),flush=True)
if __name__=='__main__':
    a.co.verify();guard=open(H/'state'/'run.lock','a')
    fcntl.flock(guard,fcntl.LOCK_EX|fcntl.LOCK_NB)
    stage=sys.argv[1]
    assert stage in ('all','fit','score')
    if stage=='all':run('inputs','p1b_data.py')
    if stage!='score':
        run('preflight','p1b_net.py','smoke')
        fit()
    if stage!='fit':run('score','p1b_score.py')
