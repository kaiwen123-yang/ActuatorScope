"""P1P reference: replay previously closed P1O models on the new histories, same raw input and nominal plan."""
import json,fcntl,sys,os,subprocess as sp
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import numpy as np, torch as t
import p1k_run as old
import p1p_score as now
from p1p_data import D,co,TEST
from p1p_score import tr,SCALES
def spec(k):return old.job(k,4)
def out(k):return D/'pred'/('previous_'+k+'.npz')
def signature(k):return [co.sha(__file__),*now.signature(),old.receipt(spec(k))['sha']]
@t.inference_mode()
def run(k):
    t.set_num_threads(5);t.backends.mha.set_fastpath_enabled(False)
    model=old.tr.load(spec(k),device='cpu')
    rows={};stats={}
    for tag in TEST:
        x,c,u,y,w=tr.pack.load(tag)
        args=[t.from_numpy(a)for a in (np.ascontiguousarray(x[:,:,:7]),c,u)]
        pred=t.cat([model(*block)for block in zip(*(a.split(128)for a in args))])
        t.testing.assert_close(pred[:,1,:2],pred[:,3,:2],atol=2.e-5,rtol=2.e-5)
        assert t.isfinite(pred).all()
        rows[tag]=pred.numpy()*SCALES
        truth=now.d.read(tag,['truth'])['truth'].astype(float)
        stats[tag]=now.score(truth,[rows[tag]],tag in now.PAIRS)[0]
        print(k,tag,flush=True)
    co.save(out(k),**rows)
    co.write(out(k).with_suffix('.json'),dict(source=signature(k),sha=co.sha(out(k)),metrics=stats))
def launch(k):
    sp.run([sys.executable,'-Bu',__file__,k],env=dict(os.environ,OMP_NUM_THREADS='5',MKL_NUM_THREADS='5'),check=True)
def main():
    modes=('joint','gru','attention')
    with (D/'state'/'previous.lock').open('a')as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        with ThreadPoolExecutor(3)as pool:list(pool.map(launch,modes))
        stats={k:json.loads(out(k).with_suffix('.json').read_text())for k in modes}
        for k,r in stats.items():
            assert r['sha']==co.sha(out(k)) and r['source']==signature(k)
        co.write(D/'reports'/'previous.json',dict(scope='optional P1O frozen 3M, one seed, synthetic transfer only',prior=stats))
if __name__=='__main__':
    co.verify()
    if len(sys.argv)>1:run(sys.argv[1])
    else:main()
