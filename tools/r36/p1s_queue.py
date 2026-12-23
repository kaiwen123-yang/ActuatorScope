"""D57 P1S. Six concurrent training processes. No scheduler timeout and no test-driven selection."""
import time,os,sys,shutil,fcntl,subprocess as sp,json
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor,as_completed
import p1s_train as tr
from p1s_data import co,D
HERE=Path(__file__).resolve().parent
PRIMARY=('abc','gru','flat','untyped','noaux','detach','unpaired')
DIAG=('noquiet','rigid','nosense','direct')
def spec(mode,seed=4911,level=1):return (mode,level,24,seed)
def jobs():
    return [spec(k,j)for j in tr.SEEDS for k in PRIMARY[:2]]+[spec(k,j)for j in tr.SEEDS for k in PRIMARY[2:]]+[
        spec(k)for k in DIAG]+[spec(k,level=l)for l in (0,2)for k in ('abc','gru')]
def signature():return [co.sha(__file__),co.sha(tr.PLAN),*tr.code()]
def pilot(mode,l):
    f=D/'reports'/f'pilot_{mode}_{l}.json'
    rec=tr.read(f)
    assert rec['source']==tr.code() and len(rec['steps'])==8 and rec['tests']['shared']<.00006
    return rec
def worker(s):
    name=tr.key(s)
    if tr.path(s).with_suffix('.json').exists():tr.receipt(s);return
    print('START',time.strftime('%T'),name,flush=True)
    env=dict(os.environ,OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',S_GPU='.205'if s[1]==2 else '.16')
    with (D/'logs'/(name+'.log')).open('a')as log:
        rc=sp.run([sys.executable,'-Bu',str(HERE/'p1s_train.py'),*map(str,s)],env=env,stdout=log,stderr=log).returncode
    co.write(D/'state'/(name+'.json'),dict(rc=rc,spec=s))
    if rc:raise RuntimeError(name)
    r=tr.receipt(s)
    print('DONE',time.strftime('%T'),name,r['curve'][-1]['valid'],flush=True)
def finish():
    assert len(jobs())==len(set(jobs()))==29
    rows={}
    for s in jobs():
        r=tr.receipt(s)
        result=tr.read(D/'state'/(tr.key(s)+'.json'))
        assert result['rc']==0 and result['spec']==list(s)
        rows[tr.key(s)]=r['sha']
    assert len(set(rows.values()))==len(rows)
    co.write(D/'state'/'trained.json',dict(source=signature(),models=rows))
    print('TRAINED',len(rows),flush=True)
def main():
    co.verify()
    with (D/'state'/'train.lock').open('a')as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if sys.argv[1:]==['finalize']:return finish()
        checks={f'{s[0]}_{s[1]}':pilot(s[0],s[1])for s in jobs()}
        assert len(checks)==15 and tr.BATCH==512
        co.write(D/'state'/'pilots.json',checks)
        assert shutil.disk_usage(D).free>40*2**30
        free=int(sp.check_output(['nvidia-smi','--query-gpu=memory.free','--format=csv,noheader,nounits']).decode().splitlines()[0])
        lanes=min(6,int(os.getenv('S_LANES','6')),free//15600)
        assert lanes>0
        print('LANES',lanes,free,flush=True)
        failures=[]
        with ThreadPoolExecutor(lanes)as pool:
            fs={pool.submit(worker,s):s for s in jobs()}
            for f in as_completed(fs):
                try:f.result()
                except Exception as err:failures.append(str(err));print('FAILED',fs[f],err,flush=True)
        if failures:raise RuntimeError(failures)
        finish()
if __name__=='__main__':main()
