"""Condition on unseen headroom. The motor current request is bounded at midpoint sub-stages."""
from common import *
import b2_plant as b,b2_align as aligned,b2_data as data,b2_cuda as gpu
import torch as t
import ctypes as ct,fcntl,subprocess,sys
from functools import lru_cache
from concurrent.futures import ThreadPoolExecutor

BASE=b.HOME/"limits"
BASE.mkdir(exist_ok=True)
Q=12
CHANNELS=[0,1,2,3,4,6,7,8,9,5,11,12,13]
def source():
    code=gpu.source().split("__device__ void pack")[0]
    # Explicitly record the two current requests used by each midpoint update.
    return code+r"""
__global__ void cap(int n, const float* d,const float* u,const float* c,float* out){
 int j=blockIdx.x*blockDim.x+threadIdx.x;if(j>=n)return;
 auto z=u+16*j;auto nom=d+13*j;
 World w(nom,z,nom[12]>.5f);
 float x[7]={},neg=-1.f,pos=-1.f,base=-1.f;
 float req=0.f;
 for(int tick=0;tick<360;tick++){
   if(tick==240)w.reset(x);
   Plant a=w.at(tick);
   float target=tick<a.lag?0.f:c[j*60+(tick-a.lag)/10];
   float scale=a.imax*.66666666666667f;
   for(int i=0;i<2;i++){
     float y[7],tmp[7];
     a.deriv(x,target,0,y);
     for(int k=0;k<7;k++)tmp[k]=x[k]+.00025f*y[k];
     float r0=(a.kp*(x[5]-x[0])-a.kd*x[1])/a.kt;
     float r1=(a.kp*(tmp[5]-tmp[0])-a.kd*tmp[1])/a.kt;
     req=fmaxf(req,fmaxf(fabsf(r0),fabsf(r1))/scale);
     if(tick<240)base=req;
     neg=fmaxf(neg,-fminf(r0,r1)/scale);pos=fmaxf(pos,fmaxf(r0,r1)/scale);
     a.deriv(tmp,target,0,y);
     for(int k=0;k<7;k++)x[k]+=.0005f*y[k];
   }
 }
 out[j*4]=2.f*(req-1.f);out[j*4+1]=2.f*(base-1.f);out[j*4+2]=neg;out[j*4+3]=pos;
}
extern "C" int limits(int n,const float* d,const float* u,const float* c,float* out,cudaStream_t stream){
 cap<<<(n+127)/128,128,0,stream>>>(n,d,u,c,out);return (int)cudaGetLastError();
}
"""
@lru_cache(maxsize=1)
def function():
    arch="".join(str(v) for v in t.cuda.get_device_capability())
    code=source()
    path=b.HOME/("cap_"+arch+"_"+hashlib.sha256(code.encode()).hexdigest()[:16]+".so")
    with open(b.HOME/"compile.lock","a") as f:
        fcntl.flock(f,fcntl.LOCK_EX)
        if not path.exists():
            inp=path.with_suffix(".cu");inp.write_text(code)
            tmp=path.with_suffix(f".{os.getpid()}.part")
            subprocess.run([os.getenv("NVCC","/usr/local/cuda/bin/nvcc"),"-std=c++17","-O3","--fmad=false","-arch=sm_"+arch,
                            "--shared","-Xcompiler","-fPIC",str(inp),"-o",str(tmp)],check=True)
            tmp.replace(path)
    fn=ct.CDLL(str(path)).limits
    fn.argtypes=[ct.c_int]+[ct.c_void_p]*5;fn.restype=ct.c_int
    return fn
def query(d,z,c):
    hi=z.clone().contiguous();hi[:,2]=1
    out=d.new_empty(len(d),4)
    check(d.shape==(len(z),13) and c.shape==(len(z),60) and z.shape[1]==16,"inputs")
    gpu.invoke(function(),[len(d)],[d,hi,c,out])
    return out

def worlds(d,z,c,order=Q):
    cap=query(d,z,c)
    lower=cap[:,0].clamp(-1.,1.)
    grid=(t.arange(order,device=z.device)+.5)/order
    points=lower[:,None]+(1-lower[:,None])*grid[None]
    # If the fitted trajectory actually clipped, do not automatically extrapolate its uniform tail.
    usable=(cap[:,0]<1-1e-5)&(z[:,2]>=lower-2.e-5)
    pts=z[:,None].expand(-1,order+1,16).clone().contiguous()
    pts[:,1:,2]=t.where(usable[:,None],points,z[:,2:3])
    return cap,usable,pts

def process(d,z,c,step):
    cap,usable,pts=worlds(d,z,c)
    x,h=gpu.advance(d,pts,c)
    err=(h[:,1:]-h[:,:1]).abs().flatten(1).amax(1)
    check(float(err.max())<.0005,"non-equivalent prefix")
    m=gpu.tensor(b.actions(step))
    v=gpu.predict(d,pts,c,x,m)[:,:,:,CHANNELS]
    delta=v-v[:,:1,:]
    return dict(cap=cap.cpu().numpy(),active=usable.cpu().numpy(),err=err.cpu().numpy(),
      action=v[:,0].cpu().numpy(),effect=delta[:,1:].mean(1).cpu().numpy(),
      std=delta[:,1:].std(1,correction=0).cpu().numpy(),
      envelope=(v[:,1:]-v[:,1:,:1]).amax(1).cpu().numpy(),first=v[:,1].cpu().numpy(),last=v[:,-1].cpu().numpy())
def path(tag,i):return BASE/f"{tag}_{i:05d}.npz"
def sig():return [*aligned.sig(),sha(Path(__file__)),sha(Path(gpu.__file__))]
def read(job):
    tag,i=job;ab=aligned.path(tag,i)
    stamp=np.array([*sig(),sha(ab),sha(data.data_path(tag,i))])
    f=path(tag,i)
    if f.exists():
        with np.load(f) as v:np.testing.assert_array_equal(stamp,v["sig"])
        return None
    a=data.readpath(data.data_path(tag,i))
    sl=slice(None) if tag=="fit" else slice(None,None,data.N)
    d=a["d"][:,sl].reshape(-1,13);c=a["c"][:,sl].reshape(-1,60)
    steps=a["step"].repeat(len(d)//len(a["step"]))
    with np.load(ab) as z:
        check(z["sig"][-2]==stamp[-1],"alignment")
        return f,stamp,d,z["z"],c,steps
@t.inference_mode()
def main(tags):
    verify();t.set_num_threads(1);t.cuda.set_per_process_memory_fraction(.18)
    gpu.kernels();function()
    jobs=[(k,i) for k in tags for i in range(0,b.SPLITS[k][1],32)]
    with ThreadPoolExecutor(3) as pool:
        for j,v in enumerate(pool.map(read,jobs)):
            if v is None:continue
            f,stamp,d,z,c,steps=v
            out=process(gpu.tensor(d),gpu.tensor(z),gpu.tensor(c),steps)
            check(all(np.isfinite(x).all() for x in out.values()),"finite")
            save(f,sig=stamp,**out)
            if j%32==0:print("done",j+1,len(jobs),flush=True)
if __name__=="__main__":main(sys.argv[1:])
