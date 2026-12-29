"""Compare the independent nonlinear 10-branch loop with the original data generator."""
import json
from dx_policybank import *
NATIVE_SEED=4018201
def plan():
    verify_graph("dxtouchctl",True)
    jobs={f"t{i}":Task("mx_dxlawnative.py",(i,),files=BFILE,cpu=4)for i in range(0,48,4)}
    jobs["summary"]=Task("mx_dxlawnative.py",("summary",),tuple(jobs))
    return jobs

if __name__=="__main__":
    if sys.argv[1]=="summary":
        a=np.concatenate([np.load(dep(g)/"stats.npz")["v"]for g in json.loads(os.environ["MX_DEPS"])])
        assert len(a)==48*len(FORK_TICKS)
        result(dict(seed=NATIVE_SEED,parents=48,decisions=len(a),predictions=len(a)*M_N,
                max_error=float(a[:,0].max()),worker_threads=(1,4),concurrent_host=True,
                timing_ms=np.quantile(a[:,1:],[.5,.95,.99,1.],axis=0).tolist()))
    else:
        first=int(sys.argv[1])
        with ThreadPoolExecutor(3)as p:
            r=np.concatenate([parity(NATIVE_SEED,i,p)for i in range(first,first+4)])
        assert r[:,0].max()<1.e-8,(first,r[:,0])
        save(Path(os.environ["MX_OUT"])/"stats.npz",v=r)
        result(dict(first=first,rows=len(r)))
