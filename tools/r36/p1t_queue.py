"""Concurrent P1T unit of work. Permit overlap with the primary P1S queue with memory headroom."""
import sys,os,time,subprocess as sp,fcntl,shutil
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor,wait,FIRST_COMPLETED
import p1t_train as tr
from p1t_train import co,D,SEEDS
HERE=Path(__file__).resolve().parent
PRIMARY=('joint','gru','equal','nochart','noc','nopeak')
DIAG=('nolabel','single','norest','unpaired')
def spec(mode,seed=5011):return mode,28,seed
def jobs():
    return ([spec(k,i)for i in SEEDS for k in PRIMARY[:2]]+
        [spec(k,i)for i in SEEDS for k in PRIMARY[2:]]+[spec(k)for k in DIAG])
def signature():return [co.sha(__file__),co.sha(tr.PLAN),*tr.code()]
def completed(s):
    f=tr.path(s).with_suffix('.json')
    if not f.exists():return False
    tr.receipt(s)
    out=tr.read(D/'state'/(tr.key(s)+'.json'))
    assert not out['rc']and out['spec']==list(s)
    return True
def worker(s):
    name=tr.key(s)
    env=dict(os.environ,OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',
             T_GPU='.113'if s[0]=='gru'else '.089')
    print('START',name,time.strftime('%T'),flush=True)
    with (D/'logs'/(name+'.log')).open('a')as out:
        rc=sp.run([sys.executable,'-Bu',str(HERE/'p1t_train.py'),*map(str,s)],env=env,stdout=out,stderr=out).returncode
    co.write(D/'state'/(name+'.json'),dict(rc=rc,spec=s))
    if rc:raise RuntimeError(name)
    assert completed(s)
    print('DONE',name,time.strftime('%T'),tr.receipt(s)['curve'][-1]['valid'],flush=True)
def finalize():
    rows={}
    assert len(set(jobs()))==22
    for s in jobs():
        assert completed(s)
        rows[tr.key(s)]=tr.receipt(s)['sha']
    assert len(set(rows.values()))==len(rows)
    co.write(D/'state'/'trained.json',dict(code=signature(),files=rows))
    print('TRAINED',len(rows),flush=True)
def other():
    return shutil.which('tmux')and sp.run(['tmux','has-session','-t','=as-p1strain'],capture_output=True).returncode==0
def capacity(open_count):
    free=int(sp.check_output(['nvidia-smi','--query-gpu=memory.free','--format=csv,noheader,nounits']).decode().splitlines()[0])
    siblings=other()
    cap=1 if siblings else 6
    cap=min(cap,int(os.environ.get('T_LANES',6)))
    with Path('/sys/fs/cgroup/memory.stat').open()as f:mem={a:int(b)for a,b in (line.split()for line in f)}
    limit=Path('/sys/fs/cgroup/memory.max').read_text().strip()
    budget=128849018880 if limit=='max'else int(limit)
    # File cache is reclaimable. One worker uses about 11 GiB of immutable FP32 tensors on host.
    ram=max(0,(budget-mem['anon']-8*2**30)//(15*2**30))
    count=max(0,(free-(7400 if siblings else 4500))//11000)
    return min(cap-open_count,count,ram),free,mem['anon']//2**20
def main():
    co.verify()
    with (D/'state'/'train.lock').open('a')as lk:
        fcntl.flock(lk,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if sys.argv[1:]==['finalize']:return finalize()
        assert shutil.disk_usage(D).free>45*2**30
        pilots={}
        for k in (*PRIMARY,*DIAG):
            pilot=tr.read(D/'reports'/('pilot_'+k+'.json'))
            assert pilot['code']==tr.code()and len(pilot['steps'])==10
            pilots[k]=pilot
        co.write(D/'state'/'pilots.json',pilots)
        left=[k for k in jobs()if not completed(k)]
        active={};failed=[];changed=None
        with ThreadPoolExecutor(6)as pool:
            while left or active:
                lanes,free,host=capacity(len(active))
                if changed!=(len(left),len(active),lanes):
                    print('AVAILABLE',time.strftime('%T'),'left',len(left),'active',len(active),'slots',lanes,
                           'free_mib',free,'host_mib',host,flush=True)
                    changed=(len(left),len(active),lanes)
                for _ in range(min(len(left),lanes)):
                    s=left.pop(0)
                    active[pool.submit(worker,s)]=s
                if not active:
                    if left:time.sleep(20)
                    continue
                done,_=wait(active,timeout=30,return_when=FIRST_COMPLETED)
                for f in done:
                    s=active.pop(f)
                    try:f.result()
                    except Exception as exc:
                        failed.append((tr.key(s),str(exc)))
                        print('JOB FAILED',failed[-1],flush=True)
        if failed:raise RuntimeError(failed)
        finalize()
if __name__=='__main__':main()
