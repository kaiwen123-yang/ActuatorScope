"""Causal linearized parameter updates and fixed counterfactual queries. No outcome arguments."""
from common import *
from plantdata import PATH,H,SPLITS,BLOCK,STEP,SAMPLES
import synthetic
from scipy.linalg import expm
from concurrent.futures import ProcessPoolExecutor

BANK=RUN/"er/history"
BANK.mkdir(parents=True,exist_ok=True)
EPS=.025
BOUND=np.array([.45,.80])
PERTURB=np.array([[0.,0.],[EPS,0.],[-EPS,0.],[0.,EPS],[0.,-EPS]])
def simulate(p,hist,d,virtual):
    """Probe five nearby systems sharing inputs and a known settled reset."""
    n=len(p)
    par=p.repeat(5,axis=0)
    par[:,[7,3]]*=1+(d[:,None,:]+PERTURB).reshape(-1,2)
    step=np.stack([expm(synthetic.matrix(*r)*STEP)[:5] for r in par])
    A=step[:,:,:5]
    ref=step[:,:,5]
    state=np.zeros((n*5,5))
    trace=[]
    for goal in hist.T:
        inc=ref*goal.repeat(5)[:,None]
        for _ in range(SAMPLES):
            state=np.einsum("nij,nj->ni",A,state)+inc
        trace.append(state[:,[0,4]])
    response=np.stack(trace,1).reshape(n,5,H,2)
    if not virtual:return response,None
    # Only the last known historical reference is used. Two probes hold +/-0.02 for 20 ms.
    z=np.repeat(state[:,None,:],2,axis=1)
    last=hist[:,-1].repeat(5)[:,None]
    paths=[]
    for k in range(16):
        target=last+np.array([-.02,.02]) if k<8 else last
        z=np.einsum("nij,nkj->nki",A,z)+ref[:,None,:]*target[:,:,None]
        tau=par[:,None,2]*(z[:,:,0]-z[:,:,2])+par[:,None,3]*(z[:,:,1]-z[:,:,3])
        paths.append(np.stack([(z[:,:,2]-last)/.01,z[:,:,4]/.3,tau/.2],2))
    seq=np.stack(paths,2)
    # Signed final displacement and absolute peak current and shaft effects.
    outcomes=np.concatenate([seq[:,:,-1,:1],np.abs(seq[:,:,:,1:]).max(2)],axis=-1)
    return response,(outcomes[:,1]-outcomes[:,0]).reshape(n,5,3)

def jac(z):
    return (z[:,[1,3]]-z[:,[2,4]])/(2*EPS)

def encode(p,hist,obs):
    check(obs.shape==(len(p),H,2) and hist.shape==(len(p),H),"observations")
    scale=np.array([.001,.025])
    d=np.zeros((len(p),2))
    for it in range(3):
        y,v=simulate(p,hist,d,it==0)
        e=(obs-y[:,0])/scale
        J=(jac(y)/scale).transpose(0,2,3,1)
        info=np.einsum("ntej,ntek->ntjk",J,J).cumsum(1)
        rhs=np.einsum("ntej,nte->ntj",J,e).cumsum(1)
        update=np.linalg.solve(info+np.eye(2)*4.,rhs[...,None])[...,0]
        estimate=np.clip(d[:,None]+update,-BOUND,BOUND)
        d=estimate[:,-1]
        if it==0:
            first=d.copy()
            change=np.diff(estimate,axis=1,prepend=np.zeros_like(estimate[:,:1]))
            query=jac(v)
            msg=np.einsum("ntj,njp->ntp",change,query)
            np.testing.assert_allclose(msg.sum(1),np.einsum("nj,njp->np",first,query),atol=1.e-8)
            tokens=np.concatenate([hist[:,:,None],np.diff(hist,axis=1,prepend=0)[:,:,None],
                                   obs,e,J.reshape(len(p),H,4),estimate,change,msg],2)
    check(np.isfinite(tokens).all() and np.isfinite(d).all(),"observer")
    return {"tokens":tokens,"message":msg,"query":query,"gn1":first,"gn3":d}

def block(job):
    tag,j=job
    f=PATH/f"{tag}_{j:03d}.npz"
    dst=BANK/f.name
    sig=np.array([sha(f),sha(Path(__file__)),sha(Path(synthetic.__file__))])
    if dst.exists():
        check(np.array_equal(np.load(dst)["sig"],sig),"stale observer")
        return
    with np.load(f) as a:
        args=[a[k] for k in ("p","hist","obs")]
    val=encode(*args)
    save(dst,**val,sig=sig)

def run():
    verify()
    jobs=[(k,j) for k,(_,n) in SPLITS.items() for j in range(n//BLOCK)]
    with ProcessPoolExecutor(int(os.getenv("AS_WORKERS",14))) as pool:
        for j,_ in enumerate(pool.map(block,jobs)):
            if (j+1)%16==0:print("observer",j+1,flush=True)
    for k,(_,n) in SPLITS.items():
        records={}
        for j in range(n//BLOCK):
            with np.load(BANK/f"{k}_{j:03d}.npz") as a:
                for name in ("tokens","message","query","gn1","gn3"):
                    records.setdefault(name,[]).append(a[name])
        arrays={name:np.concatenate(v) for name,v in records.items()}
        save(BANK/f"{k}.npz",**arrays,sig=np.array([sha(PATH/f"{k}.npz"),sha(Path(__file__))]))
        print("ready",k,arrays["tokens"].shape,flush=True)
if __name__=="__main__":run()
