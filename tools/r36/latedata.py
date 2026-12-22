"""E17 teacher. Candidate perturbations first become legal after a common 40 or 80 ms prefix."""
from common import *
from concurrent.futures import ProcessPoolExecutor
import pulses as u, plantdata as pd, faults as f
from scipy.linalg import expm
import synthetic

ROOT=RUN/"er/feedback17"
ROOT.mkdir(exist_ok=True,parents=True)
N=4096
TIMES=(4,8)
CASES=("none","expected","late","short")
SEED=366602

def forcing(k):
    if k!="short":return u.pulse(k)
    x=np.zeros(pd.FUTURE);x[3:5]=.19
    return x

def plans(plan,time):
    out=plan[:,:1].repeat(3,1)
    out[:,:,time:time+2]+=np.array([0.,-.02,.02])[None,:,None]
    check(np.all(out[:,:,:time]==out[:,:1,:time]),"shared actions")
    return out

def make_block(j):
    file=ROOT/f"{j:03d}.npz"
    sig=np.array([sha(Path(__file__)),*u.sig()])
    if file.exists():
        check(np.array_equal(np.load(file)["sig"],sig),"shard")
        return
    pd.SPLITS["load"]=(SEED,N)
    p,d,hist,plan,ext=pd.inputs("load",j)
    past,_,cut=pd.reference(p,d,hist,plan,ext)
    base,J=f.history(p,hist)
    quantum=np.array([.0005,.01])
    obs=np.rint(past/quantum)*quantum
    n=len(p)
    adjusted=p.copy()
    adjusted[:,[7,3]]*=1+d
    def make(row):
        A=np.zeros((7,7))
        A[:6,:6]=synthetic.matrix(*row)
        A[3,6]=1/row[1]
        return expm(pd.STEP*A)[:5]
    matrix=np.stack([make(row) for row in adjusted])
    data={}
    for decision in TIMES:
        controls=plans(plan,decision)
        data[f"plan{decision}"]=controls
        for case in CASES:
            pulse=forcing(case)
            x=np.broadcast_to(cut[:,None,None,:],(n,2,3,5)).copy()
            observed=[];trace=[]
            for i in range(pd.FUTURE):
                inc=matrix[:,None,None,:,5]*controls[:,None,:,i,None]+matrix[:,None,None,:,6]*(pulse[i]*np.array([-1.,1.]))[None,:,None,None]
                for k in range(pd.SAMPLES):
                    x=np.einsum("nab,nsjb->nsja",matrix[:,:,:5],x)+inc
                    tau=adjusted[:,None,None,2]*(x[...,0]-x[...,2])+adjusted[:,None,None,3]*(x[...,1]-x[...,3])
                    trace.append(np.stack([x[...,2],x[...,4],tau],3))
                if i<decision:
                    np.testing.assert_array_equal(x[:,:,0],x[:,:,1])
                    np.testing.assert_array_equal(x[:,:,0],x[:,:,2])
                    observed.append(x[:,:,0][:,:,[0,4]])
            z=np.stack(trace,3)
            feed=np.rint(np.stack(observed,2)/quantum)*quantum
            if j==0:
                for index,sign in enumerate((-1,1)):
                    checkz=pd.reference(p[:4],d[:4],hist[:4],controls[:4],np.tile(sign*pulse,(4,1)))[1]
                    np.testing.assert_allclose(z[:4,index],checkz,atol=1.e-10)
            error=z[...,0]-plan[:,None,:1,:].repeat(pd.SAMPLES,axis=3)
            costs=1e3*np.sqrt(np.mean(error**2,axis=3))+2*np.abs(z[...,1:]).max(3).sum(3)
            data[f"obs{decision}_{case}"]=feed
            data[f"price{decision}_{case}"]=costs
            data[f"shaft{decision}_{case}"]=np.abs(z[...,2]).max(3)
    np.testing.assert_array_equal(data["obs4_short"],data["obs4_expected"])
    np.testing.assert_array_equal(data["obs4_late"],data["obs4_none"])
    save(file,sig=sig,p=p,hist=hist,clean=obs,base=base,J=J,**data)
if __name__=="__main__":
    verify()
    with ProcessPoolExecutor(int(os.getenv("AS_WORKERS",14))) as pool:
        for j,_ in enumerate(pool.map(make_block,range(N//pd.BLOCK))):
            if (j+1)%8==0:print("shard",j+1,flush=True)
