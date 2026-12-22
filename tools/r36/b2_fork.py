"""Counterfactual suffix data: force each first move; hand off to the SAME observation-driven controller."""
from common import *
import b2_plant as b,b2_data as data,b2_recede as r,b2_cuda as gpu,b2_align as align
import torch as t
import ctypes as ct,subprocess,fcntl,sys
from functools import lru_cache

DIR=b.HOME/"forks";DIR.mkdir(exist_ok=True)
def code():
    # Match the CPU teacher arithmetic (double, no fma) and ABC2 state-packing convention.
    prefix=gpu.source().split("__device__ void pack")[0]
    prefix=prefix.replace("float","double")
    import re
    prefix=re.sub(r'(?<=[0-9.])f\b','',prefix)
    # Use the CPU constants verbatim. GPU dynamic wrappers contain no other scalar coefficients.
    tail=gpu.source().split("__device__ void pack")[1].split("__global__ void advance")[0]
    return prefix+"__device__ void pack"+tail.replace("float","double")+r"""
__global__ void truth_step(int n,int start,int end,int sub,const double* d,const double* z,const double* cmd,
   const double* ref,const double* init,double* out,double* packet,double* cost){
 int j=blockIdx.x*blockDim.x+threadIdx.x;
 if(j>=n)return;
 auto a=d+j*13;
 World w(a,z+j*16,a[12]>.5);
 State h;
 if(start>0)loadState(h,init+j*19);
 for(int k=start;k<end;k++){
   if(k==240)w.reset(h.x);
   Plant pt=w.at(k);
   double prev=k>=pt.lag?cmd[j*60+(k-pt.lag)/10]:0.;
   h.ms(pt,prev,ref[j*60+k/10],k,sub);
   if(k%10==9){
      int idx=(j*((end-start)/10)+(k-start)/10)*2;
      packet[idx]=h.x[0];packet[idx+1]=h.x[4];
   }
 }
 pack(h,out+j*19);
 if(end==600)h.fill(cost+j*14);
}
extern "C" int step(int n,int start,int end,int sub,const double* d,const double* z,const double* c,
 const double* ref,const double* init,double* out,double* obs,double* cost,cudaStream_t stream){
 truth_step<<<(n+127)/128,128,0,stream>>>(n,start,end,sub,d,z,c,ref,init,out,obs,cost);
 return (int)cudaGetLastError();
}
"""
@lru_cache(1)
def kernel():
    arch="".join(str(v) for v in t.cuda.get_device_capability())
    src=code();f=b.HOME/("teacher_"+arch+"_"+hashlib.sha256(src.encode()).hexdigest()[:16]+".so")
    with open(b.HOME/"compile.lock","a") as stream:
        fcntl.flock(stream,fcntl.LOCK_EX)
        if not f.exists():
            inp=f.with_suffix(".cu");inp.write_text(src)
            tmp=f.with_suffix(f".{os.getpid()}.part")
            subprocess.run([os.getenv("NVCC","/usr/local/cuda/bin/nvcc"),"-std=c++17","-O3","--fmad=false",
                "-arch=sm_"+arch,"--shared","-Xcompiler","-fPIC",str(inp),"-o",str(tmp)],check=True)
            tmp.replace(f)
    fn=ct.CDLL(str(f)).step
    fn.argtypes=[ct.c_int]*4+[ct.c_void_p]*9;fn.restype=ct.c_int
    return fn
def onboard(d,z,c,ref,x,start,end,sub=4):
    n=len(c)
    check(d.shape==(n,13) and z.shape==(n,16) and c.shape==ref.shape==(n,60) and x.shape==(n,19),"plant API")
    check(0<=start<end<=600 and start%10==end%10==0,"clock")
    out=d.new_empty(n,19)
    packet=d.new_empty(n,(end-start)//10,2);cost=d.new_zeros(n,14)
    ptr=[d,z,c,ref,x,out,packet,cost]
    check(all(v.is_contiguous() and v.dtype==t.float64 and v.is_cuda for v in ptr),"plant dtype")
    err=kernel()(n,start,end,sub,*[v.data_ptr() for v in ptr],t.cuda.current_stream().cuda_stream)
    check(err==0,"cuda")
    return out,packet,cost
def double(x):return t.as_tensor(x,device='cuda',dtype=t.float64).contiguous()
def src():
    return [*align.sig(),sha(Path(__file__)),sha(Path(r.__file__)),sha(Path(gpu.__file__))]
def path(group,i):return DIR/f"{group}_{i:05d}.npz"
def inputs(group,i):
    tag="fit" if group in ("pair","explore") else group
    a=data.readpath(data.data_path(tag,i))
    if group=="pair":sl=slice(0,2)
    elif group=="explore":sl=slice(2,4)
    else:sl=slice(None,None,data.N)
    k=2 if tag=="fit" else 6
    flat=lambda name:a[name][:,sl].reshape(-1,a[name].shape[-1])
    with np.load(align.path(tag,i)) as q:
        check(q["sig"][-2]==sha(data.data_path(tag,i)),"paired input")
        est=q["z"].reshape(32,-1,16)
        loc=est[:,sl] if tag=="fit" else est
    return flat("d"),flat("z"),flat("c"),a["sd"].repeat(k,0),a["eps"].repeat(k,0),a["step"].repeat(k),loc.reshape(-1,16)
def receive(obs,noise,sd):
    return (t.round((obs+noise*sd[:,None])/obs.new_tensor(b.QUANT))*obs.new_tensor(b.QUANT)).float()
def state(x):
    d,z,ref,sd,eps,step,loc=[double(v) for v in x]
    ini=d.new_zeros(len(d),19)
    true,reported,_=onboard(d,z,ref,ref,ini,0,360)
    visible=dict(d=d.float(),sd=sd.float(),step=step.float(),reference=ref.float(),c=ref.float(),
                 y=receive(reported,eps[:,:36],sd))
    private=dict(d=d,z=z,c=ref.clone(),ref=ref,x=true,eps=eps,sd=sd)
    return visible,private,loc.float()

def clone(d):return {k:v.clone() for k,v in d.items()}
def extend(d,n,count=5):
    return {k:t.cat([v,v[:n].repeat_interleave(count,0)],0)for k,v in d.items()}
def apply(v,p,k,delta):
    start=360+20*k
    p["c"][:,36+2*k:38+2*k]+=delta[:,None].double()
    v["c"][:,36+2*k:38+2*k]+=delta[:,None]
    x,obs,y=onboard(p["d"],p["z"],p["c"],p["ref"],p["x"],start,start+20)
    p["x"]=x
    received=receive(obs,p["eps"][:,36+2*k:38+2*k],p["sd"])
    v["y"]=t.cat([v["y"],received],1)
    return y
def control(ctx,loc,k):
    # Observer interface has six admissible arrays. No simulator state is accepted.
    check(set(ctx)=={"d","sd","step","reference","c","y"} and ctx["y"].size(1)==36+2*k,"information")
    at=360+20*k
    if k:
        loc=r.gn(ctx,loc,at,2)
    x=r.deterministic(ctx,loc,at)
    menu=r.menu(ctx["step"],k)
    diff,table=r.price(ctx,x,menu,at)
    return loc,r.select(diff),table[:,0],x["x"][:,0]
def simulate(x,paired=False,collect=True):
    v,p,loc=state(x)
    n=len(loc);dev=loc.device
    packed=[];five=t.arange(5,device=dev).repeat(n)
    ids=t.full((n*(61 if collect else 1),12),-1,dtype=t.int64,device=dev)
    for k in range(12):
        loc,decision,Q,cut=control(v,loc,k)
        packed.append((loc[:n].clone(),decision[:n].clone(),Q[:n].clone(),cut[:n].clone()))
        if paired:
            # Intervene on one cause under a common prefix, with the unaltered sibling as behavior.
            decision[1:n:2]=decision[:n:2]
        if collect:
            # At each cut, fork exactly five new branches; older branches keep following their own feedback.
            m=len(loc);v=extend(v,n);p=extend(p,n)
            ids[m:m+5*n,:k]=ids[:n,:k].repeat_interleave(5,0)
            loc=t.cat([loc,loc[:n].repeat_interleave(5,0)],0)
            decision=t.cat([decision,five])
        ids[:len(decision),k]=decision
        delta=v["step"]*v["step"].new_tensor([0.,-1.,1.,-2.,2.])[decision]
        metric=apply(v,p,k,delta)
    ans={k:t.stack(values,1) for k,values in zip(("estimate","default","open","fitted"),zip(*packed))}
    ans.update(actions=ids[:n],measured=v["y"][:n],actual=metric[:n])
    check((ids>=0).all().item() and bool(t.isfinite(metric).all()),"finite trajectory")
    if collect:
        ans["response"]=metric[n:].view(12,n,5,14).transpose(0,1)
        ans["suffix"]=ids[n:].view(12,n,5,12).transpose(0,1)
    return {k:z.cpu().numpy().astype(np.uint8 if k in ("default","actions","suffix") else (np.float64 if k in ("response","actual") else np.float32))
            for k,z in ans.items()}

def validate(x,y,paired=False):
    n=len(x[0])
    if paired:np.testing.assert_array_equal(y["actions"][::2],y["actions"][1::2])
    rows=np.arange(n)[::2 if paired else 1]
    for k in range(12):
        # Re-selecting the base action must restore the whole remaining path, even after feedback.
        np.testing.assert_array_equal(y["suffix"][rows,k,y["default"][rows,k]],y["actions"][rows])
        np.testing.assert_allclose(y["response"][rows,k,y["default"][rows,k]],y["actual"][rows],atol=1.e-7,rtol=1.e-8)
        np.testing.assert_array_equal(y["suffix"][:,k,:,k],np.broadcast_to(np.arange(5),(n,5)))
        if k:np.testing.assert_array_equal(y["suffix"][:,k,:,:k],np.broadcast_to(y["actions"][:,None,:k],(n,5,k)))
    # Reintegrate two full branches per parent on the independent CPU driver, including all observations.
    d,z,c,sd,eps,step,_=x
    branch=y["suffix"][np.arange(n),np.arange(n)%12,np.arange(n)%5]
    plan=np.stack([y["actions"],branch],1)
    ground=np.stack([y["actual"],y["response"][np.arange(n),np.arange(n)%12,np.arange(n)%5]],1)
    offset=np.array([0,-1,1,-2,2],float)[plan]*step.astype('f')[:,None,None]
    h,_,truth,ym=b.run(d,z,c,offset.repeat(2,2),sub=4,feedback=True)
    measurements=b.quant(np.concatenate([h,ym[:,0]],1),eps,sd[:,None]).astype('f')
    np.testing.assert_array_equal(y["measured"],measurements)
    np.testing.assert_allclose(truth,ground,rtol=1.e-8,atol=1.e-7)
def stamp(group,i):
    tag="fit" if group in ("pair","explore") else group
    return np.array([*src(),sha(align.path(tag,i)),sha(data.data_path(tag,i))])
@t.inference_mode()
def main(group,start,end,stride):
    verify();r.bm.setup(4101,.25)
    check(group in ("pilot","pair","explore","dev","cal"),"development")
    pairs=group in ("pair","explore")
    n=b.SPLITS["fit" if pairs else group][1]
    check(0<=start<n and start%32==0 and stride%32==0,"partition")
    b.function();gpu.kernels();kernel()
    begin=time.monotonic()
    for i in range(start,min(end,n),stride):
        f=path(group,i);s=stamp(group,i)
        if f.exists():
            with np.load(f) as a:np.testing.assert_array_equal(s,a["sig"])
            continue
        x=inputs(group,i)
        y=simulate(x,pairs)
        validate(x,y,pairs)
        save(f,sig=s,**y)
        print(group,i,round(time.monotonic()-begin,1),t.cuda.max_memory_allocated()//2**20,flush=True)
if __name__=="__main__":
    main(sys.argv[1],*map(int,sys.argv[2:5]))
