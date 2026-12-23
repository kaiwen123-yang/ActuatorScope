"""P1P locked schedule. All output goes to RUN/p1p; no runtime deadline."""
import os,sys,time,subprocess as sp,fcntl,json,shutil
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor,as_completed
import p1p_train as tr
from p1p_data import D,co
HERE=Path(__file__).resolve().parent
PRIMARY=('port','gru','attention')
CONTROL=('legacy','nohold','norest','unbounded','unpaired','free','point')
def job(mode,level=1,family='rich',epochs=24,seed=4711):return mode,level,family,epochs,seed
def jobs():
    return ([job(k,seed=s)for s in tr.SEEDS for k in PRIMARY]+
          [job(k,l)for l in (2,0)for k in PRIMARY]+
          [job(k)for k in CONTROL]+
          [job(k,1,f,e)for f,e in [('ordinary',24),('half',24),('ordinary',48)]for k in ('port','gru')])
def signature():return [co.sha(__file__),co.sha(tr.REG),co.sha(D/'reports'/'pilot.json'),*tr.code()]
def run(spec):
    key=tr.name(spec)
    if tr.dest(spec).with_suffix('.json').exists():tr.receipt(spec);return
    env=dict(os.environ,OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
    print(f'{time.strftime("%T")} START {key}',flush=True)
    with (D/'logs'/(key+'.log')).open('a')as out:
        code=sp.run([sys.executable,'-Bu',str(HERE/'p1p_train.py'),*map(str,spec)],stdout=out,stderr=out,env=env).returncode
    co.write(D/'state'/(key+'.json'),dict(spec=spec,rc=code))
    if code:raise RuntimeError(key)
    r=tr.receipt(spec)
    print(f'{time.strftime("%T")} PASS {key} {r["params"]} {r["curve"][-1]["valid"]}',flush=True)
def status():
    specs=jobs()
    done=[s for s in specs if tr.dest(s).with_suffix('.json').exists()]
    print(time.strftime('%F %T'),len(done),'of',len(specs),'models',
          sum(tr.count(s)*s[3]//tr.BS for s in done),'signed steps')
    print('receipts',[(k,(D/'state'/(k+'.json')).exists())for k in
          ('generated','base','bend','packed','trained','scored','stream','audit')])
    print('errors',[(q.stem,q.read_text().strip())for q in (D/'state').glob('*.rc') if q.read_text().strip()!='0'])
def main():
    co.verify()
    assert len(jobs())==len(set(jobs()))==28
    assert sum(tr.count(s)*s[3]for s in jobs())==163577856
    assert json.loads((D/'reports'/'pilot.json').read_text())['source']==tr.code()
    assert json.loads((D/'state'/'packed.json').read_text())['sig']==tr.pack.sign()
    assert shutil.disk_usage(D).free>16*2**30
    with (D/'state'/'train.lock').open('a')as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        free=int(sp.check_output(['nvidia-smi','--query-gpu=memory.free','--format=csv,noheader,nounits']).decode().splitlines()[0])
        lanes=min(6,int(os.getenv('P1P_JOBS','6')),free//15200)
        assert lanes>0
        print('LANES',lanes,free,flush=True)
        errors=[]
        with ThreadPoolExecutor(lanes)as pool:
            active={pool.submit(run,s):s for s in jobs()}
            for future in as_completed(active):
                try:future.result()
                except Exception as error:
                    errors.append(str(error));print('FAIL',active[future],str(error),flush=True)
        if errors:raise RuntimeError(errors)
        co.write(D/'state'/'trained.json',dict(signature=signature(),models={tr.name(s):tr.receipt(s)['sha']for s in jobs()}))
        status()
if __name__=='__main__':
    if sys.argv[1:]==['status']:status()
    else:main()
