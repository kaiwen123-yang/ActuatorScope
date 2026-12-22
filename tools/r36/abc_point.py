"""Direct single-point history fitting. Six discrete timing hypotheses, final single parameter vector."""
from common import *
import abc_plant as p,abc_info as inf,abc_support as a,abc_evaluate as ev,abc_score as sc
import sys,ctypes as ct,subprocess
from concurrent.futures import ProcessPoolExecutor
from scipy.special import softmax
a.GROUPS["extra"]=(370124,2048)
PREFIX=ev.ONE.split("// Only exogenous sign")[0]+"} }"
LIB=a.ROOT/("history_"+hashlib.sha256(PREFIX.encode()).hexdigest()[:16]+".so")
def build():
    ev.build()
    if not LIB.exists():
        temp=LIB.with_suffix(f".{os.getpid()}.part")
        subprocess.run(["g++","-O3","-std=c++17","-ffp-contract=off","-shared","-fPIC","-x","c++","-","-o",str(temp)],
                       input=PREFIX,text=True,check=True)
        temp.replace(LIB)

def simulate(par,cmd):
    n=len(cmd);out=np.empty((n,24,2))
    args=[np.ascontiguousarray(x,dtype=float) for x in (par,cmd,out,np.empty((n,7)))]
    fn=ct.CDLL(str(LIB)).simulate
    fn.argtypes=[ct.c_int,ct.c_int]+[ct.c_void_p]*6;fn.restype=None
    fn(n,2,*[x.ctypes.data for x in args],None,None)
    check(np.isfinite(out).all(),"finite")
    return out

def params(base,z):
    # Independent continuous relaxations of all causal axes except discrete lag/filter.
    bits=(z[...,:4]+1)*.5
    coeff=base[:,:,0:1,:]+np.einsum("ndki,ndip->ndkp",bits,base[:,:,1:]-base[:,:,0:1])
    coeff[...,1]*=1+.375*z[...,4]
    coeff[...,2]*=1+.225*z[...,5]
    return coeff
def fit(par,cmd,y,std):
    n=len(par)
    base=np.stack([par[:,np.array([0,1,4,8,16])+2*d] for d in (0,1)],1).repeat(3,1)
    base[...,12]+=np.tile(np.arange(3),2)[None,:,None]
    # Five original binary dimensions are additive in the original parameter chart.
    bits=p.BITS[:,[0,2,3,4]]
    reconstructed=base[:,::3,:1]+np.einsum('si,ndip->ndsp',bits,base[:,::3,1:]-base[:,::3,:1])
    np.testing.assert_allclose(reconstructed[:,p.BITS[:,1],np.arange(32)],par,atol=1e-10)
    def residual(z):
        candidates=params(base,z)
        h=simulate(candidates.reshape(-1,16),cmd.repeat(6*z.shape[2],0)).reshape(n,6,-1,24,2)
        return ((h-y[:,None,None])/std).reshape(n,6,-1,48)
    def loss(z,r):return (2*np.log1p(r**2/3)).sum(-1)+.75*(z*z).sum(-1)
    z=np.zeros((n,6,1,6))
    eps=.015
    step=np.concatenate([np.zeros((1,6)),eps*np.eye(6),-eps*np.eye(6)])
    estimates=[]
    for it in range(8):
        # The physical chart remains valid in this narrow halo outside its constrained box.
        e=residual(z+step)
        r=e[:,:,0];J=(e[:,:,1:7]-e[:,:,7:13])/(2*eps)
        JW=J*(4/(3+r**2))[:,:,None,:]
        rhs=(JW@r[...,None]).squeeze(-1)+1.5*z[:,:,0]
        G=JW@J.swapaxes(-1,-2)+2.*np.eye(6)
        d=np.linalg.solve(G,rhs[...,None]).swapaxes(-1,-2)
        test=(z-d*np.array([1.,.5,.2])[None,None,:,None]).clip(-1.,1.)
        values=np.concatenate([loss(z,e[:,:,:1]),loss(test,residual(test))],2)
        cand=np.concatenate([z,test],2)
        z=np.take_along_axis(cand,values.argmin(-1)[:,:,None,None],2)
        if it in (2,7):
            k=values.min(2).argmin(1)
            estimates.append(params(base,z)[np.arange(n),k,0])
    return estimates
def worker(pair):
    idx,f=pair
    with np.load(f) as v:
        check(np.array_equal(v['sig'],a.source()),"source")
        z={k:v[k]for k in ("out","h","cmd","par","future","bank","seed")}
    if idx==0:np.testing.assert_allclose(simulate(z["par"][:,0],z["cmd"]),z["bank"][:,32*a.CENTER],atol=3e-7)
    result=[]
    low=inf.price(z['future'].astype(float)).mean(-1)
    for ch in ("clean","coarse","burst"):
        obs,std=sensor(z,idx,ch);records=[]
        for j in range(2):
            x=obs[:,j]
            r=(z["bank"]-x[:,None])/std
            w=softmax((-2*np.log1p(r*r/3)).sum((-1,-2)),1)
            acts=[inf.costs(w,low).argmin(1),ev.single(dict(p=a.library(z["par"]).reshape(a.BS,864,16),command=z["cmd"]),w).argmin(1)]
            for est in fit(z["par"],z["cmd"],x,std):
                c=ev.single(dict(p=est[:,None,:],command=z["cmd"]),np.ones((len(est),1)))
                acts.append(c.argmin(1))
            truth=inf.price(z['out'][:,j]).mean(-1)
            records.append(np.stack([inf.picked(truth,k)-truth.min(1) for k in acts],1))
        result.append(np.stack(records,1))
    return np.stack(result,1)
def main(tag):
    with ProcessPoolExecutor(int(os.getenv('AS_WORKERS',18))) as pool:
        data=np.concatenate(list(pool.map(worker,enumerate(a.files(tag)))))
    saved=np.load(a.ROOT/(tag+"_adaptive.npz"))["data"]
    np.testing.assert_allclose(data[...,0],saved[...,1],atol=1.e-8)
    w=sc.draws(len(data));out={}
    for i,ch in enumerate(("clean","coarse","burst","balanced")):
        q=data[:,i] if i<3 else data.mean(1)
        sets={}
        for j,v in enumerate(("original","continuous","paired")):
            x=q[:,j] if j<2 else q.mean(1)
            stats={}
            for m,name in enumerate(("wide","mean","GN3","GN8")):
                d=x[:,m]-x[:,0]
                stats[name]=dict(regret=float(x[:,m].mean()),wide_gain=float(d.mean()),ci=np.quantile(w@d,[.025,.975]).tolist(),
                          better=int((d>1.e-7).sum()),worse=int((d< -1.e-7).sum()))
            sets[v]=stats
        out[ch]=sets
    save(a.ROOT/(tag+"_point.npz"),regrets=data)
    report("abc_point_"+tag,root=a.GROUPS[tag][0],parents=len(data),summary=out,source=sha(Path(__file__)))
if __name__=="__main__":
    from abc_allocation import sensor
    verify();build()
    for tag in sys.argv[1:]:main(tag)
