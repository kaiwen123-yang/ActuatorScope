"""Asynchronous D57 P1F: independent input and fit lanes, then one guarded score."""
import subprocess as sp,sys,json,os,time,fcntl,concurrent.futures as cf
from pathlib import Path
import numpy as np
import p1_data as a
import p1f_net as n
H=n.H;HERE=Path(__file__).resolve().parent
def generate():
    # Starting the independent workers before any CUDA initialization.
    with cf.ProcessPoolExecutor(int(os.getenv('P1_CPU','14')))as pool:
        for root in n.ROOTS:
            path=H/'data'/f'{root}.npz'
            if path.exists():
                with np.load(path,allow_pickle=False) as fx:np.testing.assert_array_equal(fx['signature'],[*n.sources(),str(root)])
                continue
            jobs=[(root,i,root>=391044,'regular')for i in range(0,4096,128)]
            parts=list(pool.map(a.block,jobs))
            q={k:np.concatenate([z[k]for z in parts])for k in parts[0]}
            d={k:v.astype('f') if v.dtype.kind=='f'else v for k,v in q.items()}
            assert np.isfinite(d['truth']).all() and np.array_equal(d['ids'],np.arange(4096))
            a.co.save(path,signature=np.array([*n.sources(),str(root)]),**d)
            print('DATA',root,flush=True)
def launch(name,script,*args):
    target=H/'logs'/f'{name}.log'
    with target.open('a')as out:
        rc=sp.run([sys.executable,'-Bu',str(HERE/script),*map(str,args)],stdout=out,stderr=sp.STDOUT).returncode
    a.safe_json(H/'state'/f'{name}.json',dict(rc=rc,script=script,sha=a.hashfile(HERE/script)))
    print(time.strftime('%F %T'),name,rc,flush=True)
    if rc:raise RuntimeError(name+' failed')
def train():
    launch('smoke','p1f_net.py','smoke')
    free=int(sp.check_output(['nvidia-smi','--query-gpu=memory.free','--format=csv,noheader,nounits']).decode().splitlines()[0])
    slots=min(6,int(os.getenv('P1_GPU_JOBS','6')),free//11264)
    assert slots>0
    jobs=[(k,s)for k in n.MODES for s in a.SEEDS]
    with cf.ThreadPoolExecutor(slots)as pool:
        fs=[pool.submit(launch,k+str(s),'p1f_net.py',k,s)for k,s in jobs]
        for f in cf.as_completed(fs):f.result()
    receipts=[]
    for k,s in jobs:
        f=n.path(k,s);m=json.loads(f.with_suffix('.json').read_text())
        assert m['signature']==n.sig(k,s)and m['sha']==a.hashfile(f)
        receipts.append(m)
    a.safe_json(H/'state'/'trained.json',dict(models=receipts,workers=slots))
def main(stage):
    assert stage in ('data','fit','all','score')
    a.co.verify()
    lock=open(H/'state'/'active.lock','a')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    if stage=='data':generate();return
    if stage in ('fit','all'):
        with cf.ThreadPoolExecutor(2)as pool:
            task=pool.submit(launch,'make','p1f_run.py','data_only')
            train();task.result()
    if stage in ('all','score'):launch('score','p1f_score.py')
if __name__=='__main__':
    if sys.argv[1]=='data_only':a.co.verify();generate()
    else:main(sys.argv[1])
