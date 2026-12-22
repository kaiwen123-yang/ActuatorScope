"""Diagnostic. Reveal every bit except current limit, pair exact noiseless simulator histories."""
from common import *
import abc_plant as p, abc_ortho as o, abc_score as sc, abc_point as pt
import ctypes as ct
from concurrent.futures import ProcessPoolExecutor
def block(job):
    root,i=job;n=o.BS
    par,cmd,_=p.design(root,i,n)
    x=np.tile(par,(1,4,1));ids=np.arange(128)
    x[:,:,9]=par[:,(ids>>5)&1,9];x[:,:,3]=par[:,(ids>>6)&1,3]
    raw=np.empty((n,128,24,2))
    args=[x,cmd.repeat(128,0),raw,np.empty((n,128,7))]
    check(all(v.flags.c_contiguous and v.dtype==np.float64 for v in args),"ABI")
    fn=ct.CDLL(str(pt.LIB)).simulate
    fn.argtypes=[ct.c_int,ct.c_int]+[ct.c_void_p]*6;fn.restype=None
    fn(n*128,4,*[v.ctypes.data for v in args],None,None)
    ix=ids[(ids&32)==0]
    xx=x[:,ix+32]-x[:,ix]
    check((np.delete(xx,9,axis=2)==0).all() and (xx[:,:,9]<0).all(),"one change")
    same=(raw[:,ix]==raw[:,ix+32]).all((-1,-2))
    with np.load(o.dest(root,i)) as a:
        np.testing.assert_array_equal(a["sig"],o.signature())
        cost=a["cost"]
        for j in range(2):
            np.testing.assert_allclose(a["w"][:,j,ix][same],a["w"][:,j,ix+32][same],rtol=1.e-7,atol=1.e-12)
    hi=cost[:,:,ix];lo=cost[:,:,ix+32]
    # Expected risk before the external sign is observed. A shared optimal action can be chosen on ties.
    loss=((hi+lo)*.5).min(-1)-(hi.min(-1)+lo.min(-1))*.5
    check(loss.min()>-1e-8,"information")
    return np.stack([same.sum(1),*[(same&(d>1.e-7)).sum(1) for d in loss.transpose(1,0,2)],
                     *[(d*same).sum(1)/64 for d in loss.transpose(1,0,2)]],1)
def measure(root):
    with ProcessPoolExecutor(int(os.getenv("AS_WORKERS",18))) as pool:
        data=np.concatenate(list(pool.map(block,[(root,i) for i in range(0,2048,o.BS)])))
    w=sc.draws(2048)
    diff=data[:,6]-data[:,4]
    return dict(parents=len(data),pairs=len(data)*64,identical=int(data[:,0].sum()),
       positive_pairs=data[:,1:4].sum(0).astype(int).tolist(),positive_parents=(data[:,1:4]>0).sum(0).tolist(),
       lower_bound=data[:,4:].mean(0).tolist(),intervals=np.quantile(w@data[:,4:],[.025,.975],axis=0).T.tolist(),
       change=float(diff.mean()),change_ci=np.quantile(w@diff,[.025,.975]).tolist())
if __name__=="__main__":
    verify();pt.build()
    report("abc_limit_check",groups={str(r):measure(r) for r in o.ROOTS},source=sha(Path(__file__)),
           prefix=sha(Path(pt.__file__)),ortho=o.signature())
