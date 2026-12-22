"""Two-parameter history-preserving level/rate sections, with all nominal features in the past."""
from common import *
import b3_basis as basis,b3_geometry as geom,b3_roll as flow,b2_plant as b,b2_fork as f,b2_cuda as gpu
import torch as t
from functools import lru_cache
import ctypes as ct,fcntl,subprocess,sys
def source():
    return gpu.source().split("__device__ void pack")[0]+r"""
__global__ void boundary(int n,int w,int cut,const float* d,const float* z,const float* c,const float* rates,float* out){
  int j=blockIdx.x*blockDim.x+threadIdx.x;if(j>=n*w)return;
  int i=j/w;
  auto nom=d+i*13;auto q=z+i*16;
  World model(nom,q,nom[12]>.5f);
  float x[7]={},lo=.5f,hi=1.5f;
  int first=-1,last=-1;
  for(int tick=0;tick<cut;tick++){
     if(tick==240)model.reset(x);
     Plant a=model.at(tick);
     float cmd=tick<a.lag?0.f:c[i*60+(tick-a.lag)/10];
     float peak=0.f;
     for(int sub=0;sub<2;sub++){
         float y[7],u[7];
         a.deriv(x,cmd,0,y);
         for(int k=0;k<7;k++)u[k]=x[k]+.00025f*y[k];
         peak=fmaxf(peak,fabsf((a.kp*(x[5]-x[0])-a.kd*x[1])/a.kt));
         peak=fmaxf(peak,fabsf((a.kp*(u[5]-u[0])-a.kd*u[1])/a.kt));
         a.deriv(u,cmd,0,y);
         for(int k=0;k<7;k++)x[k]+=.0005f*y[k];
     }
     int stamp=tick<240?0:tick-239;
     float phase=(stamp>0?(stamp-.5f)/360.f:0.f);
     float low=fminf(peak,a.imax)/(nom[9]*(1.f+.32f*phase*rates[j]));
     lo=fmaxf(low,lo);
     if(peak>a.imax){
        if(first<0)first=stamp;
        last=stamp;
        hi=fminf(hi,low);
     }
  }
  out[4*j]=lo;out[4*j+1]=hi;out[4*j+2]=first;out[4*j+3]=last;
}
extern "C" int sections(int n,int w,int cut,const float* d,const float* z,const float* c,const float* r,
                        float* out,cudaStream_t stream){
 boundary<<<(n*w+127)/128,128,0,stream>>>(n,w,cut,d,z,c,r,out);
 return (int)cudaGetLastError();
}
"""
@lru_cache(maxsize=1)
def kernel():
    arch="".join(map(str,t.cuda.get_device_capability()))
    code=source()
    lib=b.HOME/("section_"+arch+"_"+hashlib.sha256(code.encode()).hexdigest()[:16]+".so")
    with open(b.HOME/"compile.lock","a") as stream:
        fcntl.flock(stream,fcntl.LOCK_EX)
        if not lib.exists():
            tmp=lib.with_suffix(f".{os.getpid()}.part");cu=lib.with_suffix(".cu");cu.write_text(code)
            subprocess.run([os.getenv("NVCC","/usr/local/cuda/bin/nvcc"),"-std=c++17","-O3","--fmad=false",
                "-arch=sm_"+arch,"--shared","-Xcompiler","-fPIC",str(cu),"-o",str(tmp)],check=True)
            tmp.replace(lib)
    fn=ct.CDLL(str(lib)).sections
    fn.argtypes=[ct.c_int]*3+[ct.c_void_p]*6;fn.restype=ct.c_int
    return fn
def cap(ctx,z,k,rates):
    n,w=rates.shape
    check(0<=k<12 and ctx["y"].shape==(n,36+k*2,2),"cut")
    y=z.new_empty(n,w,4)
    gpu.invoke(kernel(),[n,w,360+k*20],[ctx["d"],z.contiguous(),ctx["c"],rates.contiguous(),y])
    return y
def prior(d):
    # Prior odds of drift for latched/stream operation in the balanced mechanism design.
    active=t.where(d[:,12:13]>.5,1.,.4)
    profile=active.expand(-1,5).clone()/4.
    profile[:,2]=1.-active[:,0]
    return profile
def proposals(ctx,z,k,width,prob=None):
    # One common set of level bins, slope zero mass, and four nonzero-rate quadrature sections.
    rate=z.new_tensor(basis.RATES)[None].expand(len(z),-1).contiguous()
    sections=cap(ctx,z,k,rate)
    lo,hi,a0,a1=sections.unbind(-1)
    free=(a0<0)
    line=(a0>=0)&(a0==a1)
    rates=prior(ctx["d"]) if prob is None else prob
    phase=((a0-.5)/360.).clamp_min(0.)
    line_weight=t.where(lo<=hi+1.e-6,1./(1.+.32*phase*rate),0.)
    mass=rates*t.where(free,(hi-lo).clamp_min(0.),t.where(line,line_weight,0.))
    total=mass.sum(1,keepdim=True)
    keep=total>1.e-6
    u=(.5+t.arange(width,device=z.device))/width
    # Stratify over slope then continuous conditional level within each selected section.
    targets=u[None]*total
    cdf=mass.cumsum(1)
    index=(targets[:,:,None]>=cdf[:,None]).long().sum(2).clamp(max=rate.size(1)-1)
    at=lambda x:x.gather(1,index)
    fraction=((targets-at(cdf-mass))/at(mass).clamp_min(1.e-12)).clamp(0.,1.)
    level=at(lo)+fraction*(at(hi)-at(lo)).clamp_min(0.)
    worlds=z[:,None].expand(-1,width,16).clone().contiguous()
    worlds[:,:,2]=t.where(keep,2*(level-1.).clamp(-.5,.5),z[:,2:3])
    worlds[:,:,13]=t.where(keep,at(rate),z[:,13:14])
    return worlds,keep[:,0],sections
def replay(ctx,z,k,worlds):
    pts=t.cat([z[:,None],worlds],1)
    state,output=gpu.advance(ctx["d"],pts,ctx["c"],end=360+k*20,reference=ctx["reference"])
    err=(output[:,1:]-output[:,:1]).abs().amax((1,2,3))
    return state[:,1:],err
def select(ctx,z,k,default,mode):
    w,active,_=proposals(ctx,z,k,8)
    state,err=replay(ctx,z,k,w)
    y,_=flow.run_virtual(ctx,z,k,w,state)
    diff=flow.relative(y,default)
    q=diff.amax(1) if mode=="sector" else diff.mean(1)
    return flow.elect(q,default),q,active,err
def src():return [*flow.src(),*basis.src(),sha(Path(__file__))]
@t.inference_mode()
def test():
    verify();f.r.bm.setup(4101,.2)
    ctx,private,z=f.state(f.inputs("dev",0))
    for k in range(12):
        z,h,_,_=f.control(ctx,z,k)
        w,ok,bounds=proposals(ctx,z,k,8)
        states,err=replay(ctx,z,k,w)
        check(float(err.max())<.0005 and float(abs(w).max())<=1.,"history")
        alt=f.clone(ctx)
        alt["c"][:,36+2*k:]=.1
        t.testing.assert_close(w,proposals(alt,z,k,8)[0],rtol=0,atol=0)
        dn,zn,cn=[x.cpu().numpy().astype(float)for x in (ctx["d"],z,ctx["c"])]
        rates=t.cat([z.new_tensor(geom.GRID).expand(len(z),-1),z[:,13:14]],1)
        check0=cap(ctx,z,k,rates).cpu().numpy()
        _,lo,hi,rank,detail,seen=geom.geometry(dn,zn,cn,360+20*k,2)
        np.testing.assert_allclose(check0[...,0],lo,atol=1.e-5,rtol=1.e-5)
        np.testing.assert_allclose(check0[...,1],hi,atol=1.e-5,rtol=1.e-5)
        np.testing.assert_array_equal(check0[:,0,2:],detail[:,:2])
        print(k,int(ok.sum()),float(err.max()),flush=True)
        f.apply(ctx,private,k,ctx["step"]*z.new_tensor([0.,-1.,1.,-2.,2.])[h])
    print("conditional tests passed")
def path(tag,mode,i):return b.HOME/"closed"/f"{tag}_{mode}_12_{i:05d}.npz"
def sig(tag,i,mode):return np.array([*src(),*f.stamp(tag,i),mode])
@t.inference_mode()
def batch(tag,mode,start,end,stride,combine):
    verify();f.r.bm.setup(4101,.22)
    check(tag in ("pilot","dev","cal") and mode in ("sector","volume"),"development")
    check(0<=start<end<=b.SPLITS[tag][1] and stride%32==0 and 1<=combine<=4,"batch")
    tic=time.monotonic();jobs=[]
    for i in range(start,end,stride):
        dst=path(tag,mode,i)
        if dst.exists():
            with np.load(dst) as q:np.testing.assert_array_equal(q["sig"],sig(tag,i,mode))
        else:jobs.append(i)
    for j in range(0,len(jobs),combine):
        items=jobs[j:j+combine]
        x=tuple(np.concatenate(rows)for rows in zip(*[f.inputs(tag,i)for i in items]))
        out=flow.live(x,mode,policy=select)
        for h,i in enumerate(items):
            save(path(tag,mode,i),sig=sig(tag,i,mode),**{key:y[192*h:192*(h+1)]for key,y in out.items()})
        print(tag,mode,items,round(time.monotonic()-tic,1),out["err"].max(),flush=True)
if __name__=="__main__":
    if sys.argv[1]=="test":test()
    else:batch(sys.argv[1],sys.argv[2],*map(int,sys.argv[3:]))
