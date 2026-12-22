"""Counterfactual common-policy futures from fitted devices only. At every node the rollout
controller observes just its own virtual packets. Hard-limit cases share the same prefix."""
from common import *
import b2_fork as forks,b2_plant as b,b2_data as data,b2_recede as r,b2_limit as cap,b2_cuda as gpu
import torch as t
import numpy as np
from functools import lru_cache
import os,sys,hashlib,fcntl,subprocess,ctypes as ct
DIR=b.HOME/"roll_predictions";DIR.mkdir(exist_ok=True)
def source():
    s=cap.source()
    check(s.count('int n, const float* d')==1 and s.count('tick<360;')==1,"threshold")
    return (s.replace('int n, const float* d','int n,int end, const float* d')
              .replace('tick<360;','tick<end;')
              .replace('int limits(int n,const float*','int limits(int n,int end,const float*')
              .replace('>>>(n,d,u,c,out)','>>>(n,end,d,u,c,out)'))
@lru_cache(1)
def kernel():
    arch="".join(str(v) for v in t.cuda.get_device_capability())
    s=source();lib=b.HOME/("livecap_"+arch+"_"+hashlib.sha256(s.encode()).hexdigest()[:16]+".so")
    with open(b.HOME/"compile.lock","a") as stream:
        fcntl.flock(stream,fcntl.LOCK_EX)
        if not lib.exists():
            cu=lib.with_suffix(".cu");cu.write_text(s)
            out=lib.with_suffix(f".{os.getpid()}.part")
            subprocess.run([os.getenv("NVCC","/usr/local/cuda/bin/nvcc"),"-std=c++17","-O3","--fmad=false",
                "-arch=sm_"+arch,"--shared","-Xcompiler","-fPIC",str(cu),"-o",str(out)],check=True)
            out.replace(lib)
    fn=ct.CDLL(str(lib)).limits
    fn.argtypes=[ct.c_int,ct.c_int]+[ct.c_void_p]*5;fn.restype=ct.c_int
    return fn

def proposals(ctx,loc,k,width):
    d=ctx["d"];cmd=ctx["c"]
    z=loc.contiguous()
    upper=z.clone();upper[:,2]=1
    threshold=z.new_empty(len(z),4)
    gpu.invoke(kernel(),[len(z),360+k*20],[d,upper,cmd,threshold])
    l=threshold[:,0].clamp(-1,1)
    allowed=(threshold[:,0]<1.-1e-5)&(z[:,2]>=l-2.e-5)
    worlds=z[:,None].expand(-1,width,16).clone().contiguous()
    # First particle: plug-in physical device. Other entries: quadrature over the censored direction.
    if width>1:
        candidate=l[:,None]+(1-l[:,None])*((.5+t.arange(width-1,device=d.device))/(width-1))
        worlds[:,1:,2]=t.where(allowed[:,None],candidate,z[:,2:3])
    x,y=gpu.advance(d,worlds,cmd,end=360+k*20,reference=ctx["reference"])
    return worlds,x,threshold,allowed,abs(y-y[:,:1]).amax((1,2,3))
def repeat(block,w):
    return {k:x.repeat_interleave(w,dim=0)for k,x in block.items()}
def append(left,right):
    if not left:return right
    return {k:t.cat([v,right[k]],0) for k,v in left.items()}
def initialize(ctx,z,k,width):
    check(ctx["y"].shape[1]==36+2*k and set(ctx)=={"d","sd","step","reference","c","y"},"causality")
    worlds,x,threshold,ok,err=proposals(ctx,z,k,width)
    # No access to the next measured packet. All competing actions share the same controller prior.
    repeat5=lambda v:v.flatten(0,1).repeat_interleave(5,0)
    actor=repeat(ctx,width*5)
    sim=dict(device=repeat5(worlds).reshape(-1,1,16),state=repeat5(x).reshape(-1,1,19))
    state=z.repeat_interleave(width*5,0)
    moves=t.arange(5,device=z.device).repeat(len(z)*width)
    return actor,sim,state,moves,threshold,ok,err

def commit(ctx,sim,j,choice,eps):
    value=ctx["step"]*ctx["step"].new_tensor([0.,-1.,1.,-2.,2.])[choice]
    ctx["c"][:,36+2*j:38+2*j]+=value[:,None]
    new,y=gpu.advance(ctx["d"],sim['device'],ctx["c"],360+20*j,380+20*j,sim["state"],ctx["reference"])
    sim["state"]=new
    grid=value.new_tensor(b.QUANT)
    packet=t.round((y[:,0]+eps*ctx["sd"][:,None])/grid)*grid
    ctx["y"]=t.cat([ctx["y"],packet],1)
    return value

def objective(x):
    # Full episode aggregates from the 19-dimensional kernel packing.
    return t.stack([1000*t.sqrt(x[:,17]/240.),x[:,12],(x[:,14]/240).sqrt(),x[:,13],(x[:,15]/240).sqrt(),
                    x[:,7],(x[:,9]/600).sqrt(),x[:,8],(x[:,10]/600).sqrt(),x[:,16]/240,x[:,11]/600],1)
def schedule(x,anchor,history,width,noise=None):
    n=len(anchor);dev=anchor.device
    if noise is None:noise=anchor.new_zeros(n,width,24,2)
    runs=(n*width*5)
    pos=0
    dynamic={};sysstate={};locations=None
    # Save predicted continuation moves, not observations from other real branches.
    plan=t.full((12*runs,12),-1,dtype=t.int8,device=dev)
    caps=[];flags=[];errors=[]
    for k in range(12):
        if k:
            locations,choice,_,_=forks.control(dynamic,locations,k)
        ctx=dict(d=x["d"],reference=x["reference"],c=x["c"].clone(),step=x["step"],sd=x["sd"],
                 y=x["y"][:,:36+k*2].contiguous())
        if k:ctx['c'][:,36:36+2*k]+=history[:,:k].repeat_interleave(2,1)
        z=anchor[:,k].contiguous()
        actor,phys,loc,moves,frontier,available,err=initialize(ctx,z,k,width)
        caps.append(frontier);flags.append(available);errors.append(err)
        dynamic=append(dynamic,actor);sysstate=append(sysstate,phys)
        locations=t.cat([locations,loc]) if k else loc
        decision=t.cat([choice,moves]) if k else moves
        pos+=runs;plan[:pos,k]=decision.to(t.int8)
        shock=noise[:,:,2*k:2*k+2].reshape(n*width,2,2).repeat_interleave(5,0).repeat(k+1,1,1)
        commit(dynamic,sysstate,k,decision,shock)
    pay=objective(sysstate["state"][:,0]).reshape(12,n,width,5,11).transpose(0,1)
    actions=plan.reshape(12,n,width,5,12).transpose(0,1)
    return dict(y=pay,action=actions,frontier=t.stack(caps,1),available=t.stack(flags,1),error=t.stack(errors,1))
def signature():return [*forks.src(),sha(Path(__file__)),sha(Path(cap.__file__))]
def dest(tag,i,width):return DIR/f"{tag}_{i:05d}_{width}.npz"
def inputs(tag,i,sl):
    nominal,_,ref,std,_,step,_=forks.inputs(tag,i)
    with np.load(forks.path(tag,i)) as f:
        np.testing.assert_array_equal(f["sig"],forks.stamp(tag,i))
        obs=f['measured'][sl];est=f['estimate'][sl]
        acts=f['actions'][sl]
    step=gpu.tensor(step[sl])
    hist=step[:,None]*step.new_tensor([0.,-1.,1.,-2.,2.])[t.as_tensor(acts.astype(int),device="cuda")]
    x=dict(d=gpu.tensor(nominal[sl]),c=gpu.tensor(ref[sl]),reference=gpu.tensor(ref[sl]),step=step,
           sd=gpu.tensor(std[sl]),y=gpu.tensor(obs))
    return x,gpu.tensor(est),hist

def test():
    x,z,cmd=inputs('pilot',0,slice(0,3))
    a=schedule(x,z,cmd,5)
    v={k:u.clone() for k,u in x.items()}
    v["y"][:,36:]+=3.
    altered=z.clone();altered[:,1:]=0
    q=schedule(v,altered,cmd+1,5)
    # No measured continuation can influence the first cut, including its virtual closed-loop suffix.
    for k in ("y","action","frontier","available"):
        t.testing.assert_close(a[k][:,0],q[k][:,0],atol=0,rtol=0)
    t.testing.assert_close(a["frontier"][:,0],cap.query(x["d"],z[:,0],x["c"]),atol=0,rtol=0)
    # At the final step a fixed plug-in world must match the ordinary one-step price exactly.
    with np.load(forks.path("pilot",0)) as f:
        direct=gpu.tensor(f["open"][:3,-1,:,:][:,:,[0,1,2,3,4,6,7,8,9,5,10]])
    t.testing.assert_close(a["y"][:,-1,0],direct,atol=2e-5,rtol=2.e-5)
    print("virtual sensor and prefix tests passed")

@t.inference_mode()
def main(group,start,end,stride,width,chunk):
    verify();r.bm.setup(4101,.24)
    if group=="check":test();return
    check(group in ("pilot","dev","cal","pair","explore"),"development")
    size=b.SPLITS["fit" if group in ("pair","explore") else group][1]
    rows=64 if group in ("pair","explore") else 192
    check(0<=start<end<=size and stride%32==0 and width in (1,5,9,13),"settings")
    tic=time.monotonic()
    for i in range(start,end,stride):
        out=dest(group,i,width)
        ids=np.array([*signature(),str(width),sha(forks.path(group,i))])
        if out.exists():
            with np.load(out) as f:np.testing.assert_array_equal(ids,f["sig"])
            continue
        elements=[]
        for j in range(0,rows,chunk):
            v=schedule(*inputs(group,i,slice(j,j+chunk)),width)
            elements.append({k:val.cpu().numpy() for k,val in v.items()})
        a={k:np.concatenate([x[k]for x in elements]) for k in elements[0]}
        check(all(np.isfinite(x).all() for x in a.values()),"finite prices")
        check(a["error"].max()<.0005,"same history")
        save(out,sig=ids,**a)
        print(group,i,width,round(time.monotonic()-tic,1),round(float(a["error"].max()),7),
              t.cuda.max_memory_allocated()//2**20,flush=True)
if __name__=="__main__":main(sys.argv[1],*map(int,sys.argv[2:]))
