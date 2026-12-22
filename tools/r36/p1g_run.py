"""D57 synthetic P1G queue. No background deadline. No live device interaction."""
import os,sys,subprocess as sp,concurrent.futures as cf,time,json,fcntl,shutil
from pathlib import Path
import p1g_plant as p
H=p.H;HERE=Path(__file__).resolve().parent
def launch(job,name,*args,cpu=1):
    env=dict(os.environ,OMP_NUM_THREADS=str(cpu),OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1')
    script=HERE/('p1g_'+name+'.py')
    with (H/'logs'/(job+'.log')).open('a')as stream:
        code=sp.run([sys.executable,'-Bu',str(script),*map(str,args)],env=env,stdout=stream,stderr=sp.STDOUT).returncode
    p.co.write(H/'state'/(job+'.json'),dict(job=job,sha=p.co.sha(script),args=args,rc=code))
    print(time.strftime('%F %T'),job,code,flush=True)
    if code:raise RuntimeError(job+' failed. Inspect logs.')
def fit():
    import p1g_net as net
    launch('netsmoke','net','smoke')
    free=int(sp.check_output(['nvidia-smi','--query-gpu=memory.free','--format=csv,noheader,nounits']).decode().splitlines()[0])
    workers=min(free//13700,6,int(os.getenv('P1_GPU_JOBS','6')))
    assert workers>=1 and shutil.disk_usage(H).free>2**32
    print('LANES',workers,free,flush=True)
    jobs=[(k,s)for k in net.MODES for s in p.SEEDS]
    with cf.ThreadPoolExecutor(workers)as pool:
        futures=[pool.submit(launch,k+str(s),'net',k,s)for k,s in jobs]
        for f in cf.as_completed(futures):f.result()
    trained=[]
    for k,s in jobs:
        dest=net.dest(k,s)
        v=json.loads(dest.with_suffix('.json').read_text())
        assert v['sig']==net.signature(k,s) and v['sha']==p.co.sha(dest) and v['step']==net.STEPS
        trained.append(v)
    p.co.write(H/'state'/'trained.json',dict(models=trained,lanes=workers))
    print('VERIFIED',len(trained),flush=True)
def main(stage):
    assert stage in ('all','inputs','fit','score')
    p.co.verify()
    guard=open(H/'state'/'queue.lock','a');fcntl.flock(guard,fcntl.LOCK_EX|fcntl.LOCK_NB)
    if stage in ('all','inputs'):
        tags=(*p.SPLIT,*p.STRESS)
        launch('teacher','plant',*tags,cpu=int(os.getenv('P1_CPU','18')))
        launch('search','bank',*tags)
        launch('clocks','refine',*tags)
        launch('preflight','check',cpu=12)
    if stage in ('all','fit'):fit()
    if stage in ('all','score'):launch('summary','score')
if __name__=='__main__':main(sys.argv[1])
