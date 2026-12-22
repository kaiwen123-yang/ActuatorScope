"""ABC2 strong point references. The inferred mode never reads a simulated label."""
from common import *
import b2_plant as b, b2_data as data, b2_inverse as inv
from concurrent.futures import ProcessPoolExecutor
import sys
DIR=b.HOME/"points"
DIR.mkdir(exist_ok=True)
def sig():return [*inv.source(),sha(Path(__file__))]
def path(tag,i):return DIR/f"{tag}_{i:05d}.npz"
def solve(d,c,h,std,init,cost,rounds=8):
    # Compare the same prior with deliberately different starts for gain saturation and load.
    center=init.astype(float);best=cost.astype(float)
    origins=np.zeros(len(d),int)
    for j,(lim,payload) in enumerate(((-.8,-.5),(-.8,.5),(.65,-.5),(.65,.5))):
        x=np.zeros_like(center)
        x[:,2]=lim;x[:,11]=payload
        sol=inv.fit(d,c,h,std,iters=rounds,init=x)
        new=sol[f"val{rounds}"]
        ix=new<best
        origins[ix]=j+1
        best=np.minimum(best,new)
        center[ix]=sol[f"z{rounds}"][ix]
    return center,best,origins
def block(job):
    tag,i=job
    src=np.array([*sig(),sha(inv.path(tag,i)),sha(data.data_path(tag,i))])
    f=path(tag,i)
    if f.exists():
        with np.load(f) as v:np.testing.assert_array_equal(v["sig"],src)
        return
    x=data.readpath(data.data_path(tag,i))
    d,c,y,sd=inv.batch(tag,i)
    with np.load(inv.path(tag,i)) as z:
        np.testing.assert_array_equal(z["sig"],[*inv.source(),src[-1]])
        gl=z["z8"].astype(float);loss=z["val8"].astype(float)
        nominal=z["z0"];three=z["z3"]
    # Compute only the passive baseline for early large runs; append nonpassive views in the full activation study.
    ix=np.arange(0,len(d),data.N)
    check(np.all(x["probe"].reshape(-1)[ix]==0),"passive")
    items=[]
    for sl in np.array_split(ix,2):
        args=[a[sl] for a in (d,c,y,sd)]
        alt,val,orig=solve(*args,gl[sl],loss[sl])
        static=inv.fit(*args,iters=8,static=True)
        initial=inv.fit(d[sl],c[sl],y[sl,:24],sd[sl],iters=8,static=True)
        items.append((alt,val,orig,static['z8'],initial['z8']))
    alt,val,orig,fixed,blind=[np.concatenate(v) for v in zip(*items)]
    check(np.all(val<=loss[ix]+1e-6),"monotone")
    models=np.stack([nominal[ix],blind,fixed,three[ix],gl[ix],alt],1)
    save(f,sig=src,models=models.astype('f'),objective=val,choice=orig)
NAMES=("nominal","carry","static","GN3","GN8","multiGN")
def main(tags):
    verify();b.function()
    tasks=[(q,j) for q in tags for j in range(0,b.SPLITS[q][1],32)]
    with ProcessPoolExecutor(int(os.getenv("AS_WORKERS",18))) as pool:
        for i,_ in enumerate(pool.map(block,tasks)):
            if i%4==0:print("blocks",i+1,len(tasks),flush=True)
    print("complete",tags)
if __name__=="__main__":main(sys.argv[1:])
