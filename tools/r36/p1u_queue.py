"""Share the remaining host/GPU capacity with the preceding P1T queue, then expand up to six."""
import time,os,sys,subprocess as sp,shutil,fcntl
from pathlib import Path
from concurrent.futures import wait,FIRST_COMPLETED,ThreadPoolExecutor
import p1u_train as tr
from p1u_train import co,D,net,SEEDS,EPOCHS,parent,read
HERE=Path(__file__).resolve().parent
def spec(mode,seed=5011):return mode,EPOCHS,seed
def jobs():return [spec(k,j)for modes in (net.MODES[:2],net.MODES[2:])for j in SEEDS for k in modes]
def code():return [co.sha(__file__),co.sha(tr.PLAN),*tr.source()]
def complete(s):
    if not tr.path(s).with_suffix('.json').exists():return False
    meta=read(D/'state'/(tr.key(s)+'.json'))
    assert meta['rc']==0 and meta['job']==list(s)
    tr.receipt(s)
    return True
def worker(s):
    name=tr.key(s)
    env=dict(os.environ,OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',U_GPU='.117')
    print('START',name,time.strftime('%T'),flush=True)
    with (D/'logs'/(name+'.log')).open('a')as out:
        result=sp.run([sys.executable,'-Bu',str(HERE/'p1u_train.py'),*map(str,s)],env=env,stdout=out,stderr=out)
    co.write(D/'state'/(name+'.json'),dict(rc=result.returncode,job=s))
    if result.returncode:raise RuntimeError(name)
    assert complete(s)
    print('DONE',name,tr.receipt(s)['curve'][-1]['valid'],time.strftime('%T'),flush=True)
def alive(name):
    return shutil.which('tmux')and sp.run(['tmux','has-session','-t','='+name],capture_output=True).returncode==0
def slots(n):
    # Reserve one lane per outstanding T job. Avoid simultaneous extra jobs during the six-way S queue.
    if alive('as-p1strain'):return 0
    t_left=sum(not parent.tr.path(s).with_suffix('.json').exists()for s in parent.jobs())if alive('as-p1ttrain')else 0
    lanes=min(6,int(os.environ.get('U_LANES',6)))-n-t_left
    if lanes<=0:return 0
    free=int(sp.check_output(['nvidia-smi','--query-gpu=memory.free','--format=csv,noheader,nounits']).decode().splitlines()[0])
    mem={k:int(v)for k,v in (row.split()for row in Path('/sys/fs/cgroup/memory.stat').read_text().splitlines())}
    maximum=Path('/sys/fs/cgroup/memory.max').read_text().strip()
    limit=int(maximum)if maximum!='max'else 120*2**30
    return max(0,min(lanes,(limit-mem['anon']-10*2**30)//(16*2**30),(free-5500)//11800))
def finalize():
    assert len(set(jobs()))==12 and all(complete(s)for s in jobs())
    co.write(D/'state'/'trained.json',dict(code=code(),files={tr.key(s):tr.receipt(s)['sha']for s in jobs()}))
    print('TRAINED',len(jobs()),flush=True)
def main():
    co.verify()
    with (D/'state'/'train.lock').open('a')as lk:
        fcntl.flock(lk,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if 'finalize'in sys.argv:return finalize()
        assert shutil.disk_usage(D).free>30*2**30
        for k in net.MODES:
            rec=read(D/'reports'/('pilot_'+k+'.json'))
            assert rec['code']==tr.source()and len(rec['steps'])==10
        remaining=[s for s in jobs()if not complete(s)]
        active={};failed=[];last=None
        with ThreadPoolExecutor(6)as pool:
            while remaining or active:
                ready=[s for s in remaining if parent.tr.path(tr.previous(s)).with_suffix('.json').exists()]
                if not ready and remaining and not alive('as-p1ttrain')and not alive('as-p1strain'):
                    raise RuntimeError(('Parent weights missing',remaining))
                count=min(len(ready),slots(len(active)))if ready else 0
                state=(len(remaining),len(ready),len(active),count)
                if last!=state:print(time.strftime('%T'),'left / ready / running / available',state,flush=True);last=state
                for s in ready[:count]:
                    assert parent.completed(tr.previous(s))
                    active[pool.submit(worker,s)]=s;remaining.remove(s)
                if not active:
                    if remaining:time.sleep(24)
                    continue
                done,_=wait(active,timeout=25,return_when=FIRST_COMPLETED)
                for job in done:
                    s=active.pop(job)
                    try:job.result()
                    except Exception as exc:
                        failed.append((tr.key(s),str(exc)))
                        print('FAILED',failed[-1],flush=True)
        if failed:raise RuntimeError(failed)
        finalize()
if __name__=='__main__':main()
