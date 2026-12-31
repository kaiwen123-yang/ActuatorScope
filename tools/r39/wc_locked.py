"""Lock the first reversal command before observing the fourth packet. Same workload bound on both policies."""
from wb_value import (P,K,ACTIONS,FLAGS,ct,cuda,call,sp,params,simulate,evalrisk,permitted,reference,evaluate,OBS,
             DIR,SRC,result,Task,verify,dep,np,torch,os,Path,lru_cache,hashlib,fcntl,FILES)
import time
PRE=np.array([(*p,a)for p in P for a in ACTIONS])
assert PRE.shape==(7007,5)
FILES=FILES+("wb_value.py","wc_axis.cu","wc_locked.py","mx_wbaxis2.py",DIR/"wbaxis2/summary/done.json")
@lru_cache(None)
def engine():
    nvcc="/usr/local/cuda/bin/nvcc"
    src=SRC/"wc_axis.cu";included=SRC/"wb_axis.cu"
    h=hashlib.sha256(src.read_bytes()+included.read_bytes()+str(FLAGS).encode()).hexdigest()[:20]
    directory=DIR.parent/"kernel";directory.mkdir(exist_ok=True)
    path=directory/("wc"+h+".so")
    with (directory/"wc.lock").open("a")as f:
        fcntl.flock(f,fcntl.LOCK_EX)
        if not path.exists():
            tmp=path.with_suffix(".build"+str(os.getpid()))
            sp.run([nvcc,*FLAGS,str(src),"-o",str(tmp)],check=True)
            tmp.replace(path)
    lib=ct.CDLL(str(path));lib.locked.argtypes=[ct.c_int]*3+[ct.c_void_p]*7
    return lib
def integrate(data,steps,pre=PRE):
    n,p=len(data),len(pre)
    assert data.shape==(n,5) and pre.shape==(p,5)and n*2*p*49<2**28
    allocate=lambda *shape:torch.empty(shape,device="cuda",dtype=torch.float64)
    y=allocate(n,2,p,49,4);obs=allocate(n,2,p,4,2)
    a=allocate(n,2,p,8);b=allocate(n,2,p,7,8)
    call(engine().locked,n,p,steps,cuda(data),cuda(pre),cuda(K),a,b,y,obs)
    assert torch.isfinite(y).all()and torch.isfinite(obs).all()
    return y,obs
def immediate(y,x):
    # The immediate benchmark has no fixed first action. Restore the original group with an equal first coefficient.
    u=torch.arange(49,device=y.device)
    h=torch.round(2.*(cuda(K[:,0])+1.5)).long()
    t=y.reshape(len(y),2,len(P),7,49,4)[:,:,:,h,u,:].contiguous()
    q=x.reshape(len(y),2,len(P),7,4,2)
    assert torch.equal(q[:,:,:,0],q[:,:,:,6])
    return t,q[:,:,:,0].contiguous()
def remain(y,x,f,t,allow):
    # Save the authorized forecasts for selection. Score the same decisions separately at denser resolution.
    risk,err=evalrisk(y,x,allow)
    ix=torch.arange(len(y),device=y.device)
    take=risk[:,:,:2].argmin(1)
    def read(v):
        return torch.stack([v[ix,:,take[:,i]]for i in range(2)],1).cpu().numpy()
    return dict(choice=take.cpu().numpy(),mean=read(x),forecast=read(y),
             valid=torch.stack([allow[ix,take[:,i]]for i in range(2)],1).cpu().numpy(),
             model_risk=risk[ix,take[:,1],1].cpu().numpy())
def process(data,epsilon,check=True):
    start=time.perf_counter()
    y,x=integrate(data,40);f,t=integrate(data,80)
    u,z=immediate(y,x);a,m=immediate(f,t)
    N=len(y);old=u[:,:,:4,:7]
    i,j,h=reference(old,torch.ones((N,4,7),device=y.device,dtype=torch.bool))
    cap=old[:,0,:,:,3].amax((1,2))
    alias=(i,7*j+h,h);strict=permitted(y,f,"both",alias,cap)
    assert strict[alias].all()
    np.testing.assert_array_equal(u[i,:,j,h].cpu().numpy(),y[i,:,alias[1],h].cpu().numpy())
    packets=remain(y,x,f,t,strict)
    packets["old"]=torch.stack((y[i,:,alias[1],h],f[i,:,alias[1],h]),1).cpu().numpy()
    packets["setting"]=data;packets["incumbent"]=torch.stack((alias[1],h),1).cpu().numpy()
    prepared=time.perf_counter()-start
    results=[];errors=[]
    def run(v,s,w,r,ok,ref,mode):
        d,test,discrepancy=evaluate(v,s,w,r,ok,ref,mode,epsilon,check)
        results.append(d);errors.extend([test,discrepancy])
    run(y,x,f,t,strict,alias,"both")
    run(u,z,a,m,permitted(u,a,"both",(i,j,h),cap),(i,j,h),"both")
    own=reference(y,permitted(y,f,"track",alias,cap))
    run(y,x,f,t,permitted(y,f,"both",own,cap),own,"own")
    summary={k:np.stack([v[k]for v in results],1)for k in results[0]}
    assert np.array_equal(summary["selected"][:,0,1],packets["choice"][:,1])
    assert np.array_equal(summary["direct"][:,0,1],packets["choice"][:,0])
    # Identity check on every branch of the immediate subset on a small implementation test only.
    if check and len(y)<=8:
        for step,l,h2 in ((40,u,z),(80,a,m)):
            full,Q=simulate(data,step)
            assert torch.max(abs(full-l))<1.e-10 and torch.max(abs(Q-h2))<1.e-10
    return summary,packets,dict(n=N,maxerr=max(errors),branches=4*len(PRE)*49*N,
         memory_mb=torch.cuda.max_memory_allocated()/1.e6,prepare_s=prepared,seconds=time.perf_counter()-start)
