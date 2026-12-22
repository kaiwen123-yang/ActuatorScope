"""Refine development quadrature and diagnose discretization at hard feasibility changes."""
from common import *
import b2_bound as bd,b2_data as data,b2_plant as b
from concurrent.futures import ProcessPoolExecutor
BASE=b.HOME/"dense"
BASE.mkdir(exist_ok=True)
def signature(f):return np.array([*data.sig(),sha(Path(bd.__file__)),sha(Path(__file__)),sha(f)])
def piece(i):
    file=data.data_path("dev",i)
    path=BASE/f"{i:05}.npz"
    if path.exists():
        with np.load(path) as a:np.testing.assert_array_equal(a["sig"],signature(file))
        return
    z=data.readpath(file)
    idx=lambda k:z[k][:,::data.N].reshape(-1,z[k].shape[-1])
    d,u,c=map(idx,("d","z","c"));step=z["step"].repeat(6)
    cap=bd.threshold(d,u,c)
    with np.load(bd.DIR/f"dev_{i:05d}.npz") as f:
        low,hi,weight=[f[k] for k in ("low","hi","mass")]
        np.testing.assert_array_equal(f["sig"],np.array([*data.sig(),sha(file),sha(Path(bd.__file__))]))
        np.testing.assert_array_equal(weight,(1.-np.minimum(cap,1))*.5)
    tables=[low,hi]
    for n in (48,96):
        tables.append(np.concatenate([bd.moments(d[s:s+24],u[s:s+24],c[s:s+24],step[s:s+24],cap[s:s+24],n)
                                     for s in range(0,len(d),24)]))
    save(path,sig=signature(file),term=weight[:,None,None]*np.stack(tables,axis=1))
def main():
    verify();b.function();bd.fn()
    jobs=range(0,b.SPLITS["dev"][1],32)
    with ProcessPoolExecutor(int(os.getenv("AS_WORKERS",18))) as pool:
        for j,_ in enumerate(pool.map(piece,jobs)):
            if j%4==0:print(j+1,len(jobs),flush=True)
    w=np.concatenate([np.load(BASE/f"{i:05}.npz")["term"] for i in jobs])
    results={}
    for j,k in enumerate((*b.FAMILY,"all")):
        v=w[j::6] if j<6 else w
        results[k]=dict(values=v.mean(0).tolist(),change=np.diff(v,axis=1).mean(0).tolist(),
                        abs_change=np.abs(np.diff(v,axis=1)).mean(0).tolist())
    report("b2_refine",n=len(w)//6,groups=results,counts=[12,24,48,96],source=sha(Path(__file__)))
    print(results["all"]["values"])
if __name__=="__main__":main()
