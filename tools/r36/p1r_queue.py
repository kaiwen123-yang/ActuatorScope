"""No training deadline. One GPU, bounded parallel processes, only signed jobs count."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor,as_completed
import os,sys,subprocess as sp,time,fcntl,json,shutil
import p1r_train as tr
from p1r_data import co,D
HERE=Path(__file__).resolve().parent
MAIN=('joint','gru','fixed','nopair')
def spec(mode,seed=4811,level=1):return (mode,level,16,seed)
def jobs():
    return ([spec(mode,j)for mode in ('joint','gru')for j in tr.SEEDS]+
         [spec(mode,j)for j in tr.SEEDS for mode in ('fixed','nopair')]+
         [spec(k)for k in ('carry','norest','open')]+[spec(k,level=0)for k in ('joint','gru')])
def sig():return [co.sha(__file__),co.sha(co.TOP/'experiments/r36/p1r_train.md'),*tr.signature()]
def pilot(s):
    name,level=s[:2]
    a=json.loads((D/'reports'/f'pilot_{name}_{level}.json').read_text())
    assert a['source']==tr.signature()and len(a['history'])==6 and a['check']['shared']<.00015
    return a
def worker(s):
    key=tr.key(s)
    if tr.path(s).with_suffix('.json').exists():tr.receipt(s);return
    print(time.strftime('%T'),'START',key,flush=True)
    env=dict(os.environ,OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
    with (D/'logs'/(key+'.log')).open('a')as f:
        rc=sp.run([sys.executable,'-Bu',str(HERE/'p1r_train.py'),*map(str,s)],env=env,stdout=f,stderr=f).returncode
    co.write(D/'state'/(key+'.json'),dict(spec=s,rc=rc))
    if rc:raise RuntimeError(key)
    r=tr.receipt(s);print(time.strftime('%T'),'SIGNED',key,r['history'][-1]['valid'],flush=True)
def main():
    co.verify()
    with (D/'state'/'training.lock').open('a')as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        assert len(set(jobs()))==len(jobs())==17
        checks={tr.key(s) :pilot(s)for s in jobs()}
        co.write(D/'state'/'pilots.json',checks)
        free=int(sp.check_output(['nvidia-smi','--query-gpu=memory.free','--format=csv,noheader,nounits']).decode().splitlines()[0])
        workers=min(6,int(os.environ.get('R_LANES','6')),free//15200)
        assert workers>0 and shutil.disk_usage(D).free>15*2**30
        print('LANES',workers,free,flush=True)
        failures=[]
        with ThreadPoolExecutor(workers)as pool:
            futures={pool.submit(worker,s):s for s in jobs()}
            for f in as_completed(futures):
                try:f.result()
                except Exception as error:
                    failures.append(tr.key(futures[f]));print('FAIL',futures[f],error,flush=True)
        if failures:raise RuntimeError(failures)
        co.write(D/'state'/'trained.json',dict(source=sig(),models={tr.key(s):tr.receipt(s)['sha']for s in jobs()}))
        print('TRAINED',len(jobs()),flush=True)
def finalize():
    """Reconstruct the aggregate receipt from signed weights. Never launch a trainer."""
    co.verify()
    with (D/'state'/'training.lock').open('a')as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        rows={}
        for s in jobs():
            rec=json.loads((D/'state'/(tr.key(s)+'.json')).read_text())
            assert rec['rc']==0 and rec['spec']==list(s)
            pilot(s)
            rows[tr.key(s)]=tr.receipt(s)['sha']
        assert len(set(rows.values()))==17
        co.write(D/'state'/'trained.json',dict(source=sig(),models=rows))
        print('REVERIFIED',len(rows),flush=True)
if __name__=='__main__':
    if sys.argv[1:]==['finalize']:finalize()
    else:main()
