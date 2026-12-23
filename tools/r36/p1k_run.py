"""No wall-clock cutoff. Re-enter a completed or interrupted queue by its receipts."""
from concurrent.futures import ThreadPoolExecutor,as_completed
import sys,subprocess as sp,time,shutil,fcntl,os,json
from pathlib import Path
import p1k_train as tr
from p1m import co,D
HERE=Path(__file__).parent
LEARN=('joint','nomemory','untied','gru','attention','point','ssm','residual')
DIRECT=('cold','rawgru','rawattn')
SCALE=('joint','gru','attention')
def job(m,l=2,b=16,s=4611):return (m,l,b,3072,s)
def groups():
    primary=[job(m,s=s)for s in tr.SEEDS for m in (*LEARN,*DIRECT)]
    scans=[[job(m,l)for m in SCALE for l in [0,1]]+[job(m,b=b)for m in SCALE for b in [1,4,64]],
            [job(m,3,b)for m in SCALE for b in (16,64)],
            [job(m,4)for m in SCALE],[job(m,5)for m in SCALE]]
    return [primary,*scans]
def jobs():return sum(groups(),[])
def sig():
    return [co.sha(__file__),co.sha(co.TOP/'experiments/r36/p1k_schedule.md'),co.sha(D/'reports'/'checks.json')]
def receipt(spec):
    dest=tr.path(spec)
    r=json.loads(dest.with_suffix('.json').read_text())
    assert r['sig']==tr.signature(spec) and r['sha']==co.sha(dest)
    assert r['step']==spec[3] and len(r['curve'])==spec[3]//256
    assert r['curve'][-1]['step']==spec[3] and r['curve'][-1]['valid']['angle']>0
    return r
def worker(spec):
    name=tr.key(*spec)
    if tr.path(spec).with_suffix('.json').exists():receipt(spec);return
    print('START',time.strftime('%F %T'),name,flush=True)
    env=dict(os.environ,OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1')
    with (D/'logs'/(name+'.log')).open('a')as out:
        code=sp.run([sys.executable,'-Bu',str(HERE/'p1k_train.py'),*map(str,spec)],env=env,stdout=out,stderr=sp.STDOUT).returncode
    co.write(D/'state'/(name+'.json'),dict(rc=code,spec=spec))
    if code:raise RuntimeError(name)
    r=receipt(spec)
    print('OK',time.strftime('%F %T'),name,r['params'],r['curve'][-1]['valid'],flush=True)
def main():
    co.verify()
    assert len(jobs())==len(set(jobs()))==60
    assert json.loads((D/'reports'/'checks.json').read_text())['sig']==tr.signature(('joint',2,16,0,4611))
    assert shutil.disk_usage(D).free>16*2**30
    with (D/'state'/'train.lock').open('a')as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        for i,group in enumerate(groups()):
            free=int(sp.check_output(['nvidia-smi','--query-gpu=memory.free','--format=csv,noheader,nounits']).decode().splitlines()[0])
            lanes=min(int(os.getenv('JO_JOBS','6')),6,free//14000)
            assert lanes>0
            print('STAGE',i,len(group),lanes,free,flush=True)
            failures=[]
            with ThreadPoolExecutor(lanes)as pool:
                active={pool.submit(worker,s):s for s in group}
                for a in as_completed(active):
                    try:a.result()
                    except Exception as e:
                        failures.append(str(e));print('FAILED',active[a],str(e),flush=True)
            if failures:raise RuntimeError(failures)
            co.write(D/'state'/f'stage{i}.json',dict(sig=sig(),models={tr.key(*s):receipt(s)['sha']for s in group}))
        co.write(D/'state'/'trained.json',dict(sig=sig(),models={tr.key(*s):receipt(s)['sha'] for s in jobs()}))
        print('P1K SIGNED',len(jobs()),flush=True)
if __name__=='__main__':main()
