"""B2 physics baseline. Damped robust nonlinear fit with diverse active-set restarts."""
from common import *
import b2_plant as b,b2_data as data
from concurrent.futures import ProcessPoolExecutor
import sys
D=16
BASE=b.HOME/"inverse"
BASE.mkdir(exist_ok=True)
def source():return [*data.sig(),sha(Path(__file__))]
def cartesian(d,z,c,steps=36,sub=2):
    n,w,_=z.shape
    h,x,_,_=b.run(d.repeat(w,0),z.reshape(-1,D),c.repeat(w,0),sub=sub,ticks=steps*10)
    return h.reshape(n,w,steps,2),x.reshape(n,w,12)

def predict(d,z,c,y,sd,steps):
    h,x=cartesian(d,z,c,steps)
    return ((h-y[:,None])/sd[:,None,None]).reshape(len(y),z.shape[1],2*steps),x

def prior(d,static=False):
    v=np.full((len(d),D),3.)
    v[:,6:11]=7.
    v[:,11:15]=5.
    v[d[:,12]>0,6:11]=1.e7
    if static:v[:,6:15]=1.e7
    return v

def student(r):
    return 2.5*np.log1p(r**2/4)
def energy(z,r,prec):
    return student(r).sum(-1)+.5*(z**2*prec[:,None]).sum(-1)
def tangent(d,z,c,y,sd,prec,delta=.018):
    # Five point saturation kinks are not assumed smooth. This is a local secant.
    h=len(y[0]);batch=len(z)
    cols=np.concatenate([np.zeros((1,D)),np.eye(D)*delta,-np.eye(D)*delta])
    tests=z[:,None]+cols
    e,x=predict(d,tests,c,y,sd,h);r=e[:,0]
    j=(e[:,1:1+D]-e[:,1+D:])/(2*delta)
    jw=j*(5/(4+r**2))[:,None]
    normal=jw@j.swapaxes(-1,-2)+np.eye(D)[None]*prec[:,None,:]
    grad=(jw@r[:,:,None]).squeeze(2)+prec*z
    return j,r,x[:,0],normal,grad

def fit(d,c,y,sd,iters=8,init=None,static=False):
    # Only history supplied to this interface. The future slots in c are overwritten.
    check(y.shape[1]<=36 and y.shape[2]==2,"history")
    c=c.copy();c[:,y.shape[1]:]=0
    s=(sd**2+b.QUANT**2/12)**.5
    n=len(d);ix=np.arange(n)
    z=np.zeros((n,D)) if init is None else init.copy()
    prec=prior(d,static)
    z[prec>1.e6]=0
    out={}
    for i in range(iters+1):
        j,r,x,normal,grad=tangent(d,z,c,y,s,prec)
        val=energy(z[:,None],r[:,None],prec)[:,0]
        if i in (0,3,iters):
            out[f"z{i}"]=z.copy()
            out[f"val{i}"]=val
        if i==iters:
            cov=np.linalg.inv(normal)
            out.update(r=r.reshape(n,-1,2),x=x,cov=cov,j=j.reshape(n,D,-1,2))
            break
        diag=np.diagonal(normal,axis1=1,axis2=2)
        step=np.linalg.solve(normal+np.eye(D)[None]*(.05/(i+1)*diag[:,None,:]+.08),grad[...,None]).squeeze(-1)
        candidates=np.clip(z[:,None]-step[:,None,:]*np.array([1.,.5,.2,.08])[:,None],-1,1)
        candidates=np.where(prec[:,None]>1.e6,0.,candidates)
        # Include the no-change iterate; deactivation may flatten the loss.
        test,_=predict(d,candidates,c,y,s,y.shape[1])
        score=energy(candidates,test,prec)
        which=score.argmin(1)
        z=np.where((score[ix,which]<val)[:,None],candidates[ix,which],z)
    check(all(np.isfinite(v).all()for v in out.values()),"fit")
    return out

def batch(tag,index):
    raw=data.readpath(data.data_path(tag,index))
    # No labels in the fitting API.
    n,s=raw["d"].shape[:2]
    d=raw["d"].reshape(n*s,13)
    c=raw["c"].reshape(n*s,60)
    y=raw["h"].reshape(n*s,36,2)
    sd=raw["sd"].repeat(s,0)
    return d,c,y,sd
def path(tag,i):return BASE/f"{tag}_{i:05d}.npz"
def block(job):
    tag,i=job
    f=path(tag,i)
    receipt=np.array([*source(),sha(data.data_path(tag,i))])
    if f.exists():
        with np.load(f) as a:np.testing.assert_array_equal(a["sig"],receipt)
        return
    d,c,y,sd=batch(tag,i)
    out=[]
    for l in range(0,len(d),96):
        sl=slice(l,l+96)
        pack=fit(d[sl],c[sl],y[sl],sd[sl])
        # Do not store a whole physical replay for each training step.
        out.append({k:v.astype(np.float32) for k,v in pack.items()})
    save(f,sig=receipt,**{k:np.concatenate([a[k] for a in out]) for k in out[0]})
def main(tags):
    verify();b.function()
    tasks=[(tag,j) for tag in tags for j in range(0,b.SPLITS[tag][1],32)]
    start=time.monotonic()
    with ProcessPoolExecutor(int(os.getenv("AS_WORKERS",18))) as pool:
        for k,_ in enumerate(pool.map(block,tasks,chunksize=1)):
            if k%8==0:print("block",k+1,len(tasks),"elapsed",round(time.monotonic()-start,1),flush=True)
    print("complete",tags)
if __name__=="__main__":main(sys.argv[1:])
