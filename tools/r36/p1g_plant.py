"""P1G teacher (CPU RK4) and observer bank (CUDA midpoint). Synthetic only."""
import os,ctypes as c,fcntl,hashlib,subprocess as sp,json,time
from pathlib import Path
from functools import lru_cache
import numpy as np
import common as co
H=co.RUN/'p1g'
for k in ('data','bank','models','reports','logs','state','tmp','pred'):
    (H/k).mkdir(parents=True,exist_ok=True)
T,A,F,W=48,4,10,16
UNIT=np.array([np.pi/1800,np.pi/252,.01]) # 0.1 deg, 10 ERPM at 14 pole pairs x 6, 0.01 A
SIGMA=np.array([.00065,.018,.015])
LOW=np.array([.0038,42.,.0009,.08,.022,.12,1.,0.])
HIGH=np.array([.014,158.,.008,.34,.195,4.2,14.,5.])
SPLIT={'pilot':(392000,256),'train':(392010,8192),'valid':(392011,1024),
       'id1':(392012,1536),'id2':(392013,1536),'ood1':(392014,1536),'ood2':(392015,1536)}
TEST=('id1','id2','ood1','ood2')
STRESS=('load','gear','friction','clock','drop','hidden')
SEEDS=(4211,4212,4213)
def src():
    return [co.sha(f)for f in (Path(__file__),Path(co.__file__),co.TOP/'config/r36.json',
                 co.TOP/'experiments/r36/p1g_plan.md')]
def check(x,n):
    if not x:raise ValueError(n)
CPP=r"""
#include <math.h>
#ifdef __CUDACC__
#define FN __device__ __forceinline__
using R=float;
#else
#define FN inline
using R=double;
#endif
struct X { R a,v,q,w,i,r,z,h; };
struct Model { R j,k,g,c,f,l; int lag,rx; R hidden; };
FN R ab(R x){return x<0?-x:x;}
FN R sat(R x,R v){return x>v?v:(x< -v?-v:x);}
FN X add(X a,X b,R t){
 return {a.a+t*b.a,a.v+t*b.v,a.q+t*b.q,a.w+t*b.w,
         a.i+t*b.i,a.r+t*b.r,a.z+t*b.z,a.h+t*b.h};
}
FN R mesh(Model p,X x){
 R y=x.a-x.q;
 R d=y-sat(y,p.g);
 R r=ab(d)/R(.0006);if(r>1)r=1;
 return p.k*d+p.c*r*(x.v-x.w);
}
FN X rhs(Model p,X x,R u){
 R f=mesh(p,x);
 R req=(22.f*(x.r-x.a)-R(.17)*x.v)/R(.60);
 R dry=p.f*(x.z+p.hidden*R(.32)*(x.h-x.z));
 R slip=ab(x.w),rel=p.l/(1.f+100.f*x.w*x.w);
 return {x.v,(R(.60)*x.i-f-R(.025)*x.v)/R(.00145),
    x.w,(f-R(.055)*x.w-dry)/p.j,
    800.f*(sat(req,R(2.6))-x.i)-12.f*x.v,120.f*(u-x.r),
    (x.w-slip*x.z)/R(.014)-rel*x.z,
    (x.w-slip*x.h)/R(.045)-R(.13)*rel*x.h};
}
FN X advance(Model p,X x,R cmd,R dt){
 X a=rhs(p,x,cmd),b=rhs(p,add(x,a,dt*R(.5)),cmd);
#ifdef __CUDACC__
 return add(x,b,dt);
#else
 X c=rhs(p,add(x,b,dt*R(.5)),cmd),d=rhs(p,add(x,c,dt),cmd);
 x=add(x,a,dt/6);x=add(x,b,dt/3);x=add(x,c,dt/3);return add(x,d,dt/6);
#endif
}
// Input u: 48 commands actually sent. A separate pointer holds only candidate plans.
// Each frame is timestamped at the 20 ms boundary, source time is a hidden offset.
FN X record(Model p,X x,const R* u,const R* plan,int k,int sub,R* out){
 R dt=R(.001)/sub; X seen=x;
 for(int m=0;m<20;m++){
    int tick=k*20+m-p.lag;
    R ref=tick<0?0:(tick<960?u[tick/20]:plan[tick/20-48]);
    for(int z=0;z<sub;z++)x=advance(p,x,ref,dt);
    if(m+1==20-p.rx)seen=x;
 }
 out[0]=seen.a;out[1]=seen.v;out[2]=seen.i;
 out[3]=x.q;out[4]=mesh(p,x);out[5]=x.i;
 out[6]=x.a-x.q;out[7]=x.z;out[8]=x.w;
 return x;
}
FN void propagate(int row,int world,int sub,int rich,const R* par,const R* past,const R* plans,R* obs,R* future){
 const R* t=par+world*9;
 Model p={t[0],t[1],t[2],t[3],t[4],t[5],int(t[6]+.5f),int(t[7]+.5f),t[8]};
 X x={};R s[9];const R* u=past+row*48;
 for(int k=0;k<48;k++){
    x=record(p,x,u,nullptr,k,sub,s);
    for(int h=0;h<rich;h++)obs[(world*48+k)*rich+h]=s[h];
 }
 if(!future)return;
 for(int b=0;b<4;b++){
    X branch=x;
    for(int k=0;k<10;k++)
      branch=record(p,branch,u,plans+(row*4+b)*10,48+k,sub,future+((world*4+b)*10+k)*9);
 }
}
#ifdef __CUDACC__
__global__ void grid(int n,int w,int sub,int rich,const R* par,const R* past,const R* plans,R* obs,R* fut){
 int idx=blockIdx.x*blockDim.x+threadIdx.x;
 if(idx<n*w)propagate(idx/w,idx,sub,rich,par,past,plans,obs,fut);
}
extern "C" int calc(int n,int w,int sub,int rich,const R* par,const R* past,const R* plans,R* obs,R* fut,cudaStream_t st){
 grid<<<(n*w+127)/128,128,0,st>>>(n,w,sub,rich,par,past,plans,obs,fut);
 return (int)cudaGetLastError();
}
#else
extern "C" int calc(int n,int w,int sub,int rich,const R* par,const R* past,const R* plans,R* obs,R* fut,void* st){
#pragma omp parallel for schedule(static)
 for(int i=0;i<n*w;i++)propagate(i/w,i,sub,rich,par,past,plans,obs,fut);
 return 0;
}
#endif
"""
@lru_cache(2)
def lib(gpu):
    if gpu:
        import torch
        arch='sm_'+''.join(map(str,torch.cuda.get_device_capability()))
        compiler=[os.getenv('NVCC','/usr/local/cuda/bin/nvcc'),'-arch='+arch,'--fmad=false','-Xcompiler','-fPIC']
    else:
        arch='cpu';compiler=['g++','-fopenmp','-ffp-contract=off','-fPIC']
    p=H/'tmp'/('plant_'+arch+hashlib.sha256(CPP.encode()).hexdigest()[:12]+'.so')
    with open(H/'state'/'compile.lock','a')as f:
        fcntl.flock(f,fcntl.LOCK_EX)
        if not p.exists():
            source=p.with_suffix('.cu' if gpu else '.cpp');source.write_text(CPP)
            out=p.with_suffix('.part')
            sp.run([*compiler,'-O3','-std=c++17','-shared',str(source),'-o',str(out)],check=True)
            out.replace(p)
    fn=c.CDLL(str(p)).calc;fn.argtypes=[c.c_int]*4+[c.c_void_p]*6;fn.restype=c.c_int
    return fn
def simulate(par,past,plans=None,sub=4):
    gpu=not isinstance(par,np.ndarray)
    n,w,h=par.shape
    assert h==9 and past.shape==(n,T) and (plans is None or plans.shape==(n,A,F)) and 1<=sub<=32
    rich=3 if plans is None else 9
    if gpu:
        import torch
        empty=lambda *s:par.new_empty(s)
        ptr=lambda a: a.data_ptr()
        assert all(t.is_cuda and t.dtype==torch.float32 and t.is_contiguous()for t in (par,past,plans) if t is not None)
        st=torch.cuda.current_stream().cuda_stream
    else:
        empty=lambda *s:np.empty(s)
        ptr=lambda a:a.ctypes.data
        assert all(t.dtype==np.float64 and t.flags.c_contiguous for t in (par,past,plans)if t is not None)
        st=None
    obs=empty(n,w,T,rich)
    future=empty(n,w,A,F,9)if plans is not None else None
    assert lib(gpu)(n,w,sub,rich,*[ptr(t)if t is not None else None for t in (par,past,plans,obs,future)],st)==0
    return obs,future
def proc(tag):
    seed,n=SPLIT['id1' if tag in STRESS else tag]
    rng=np.random.default_rng(seed);U=rng.uniform
    h=rng.uniform(size=(n,8));par=LOW+(HIGH-LOW)*h
    hidden=tag.startswith('ood')or tag=='hidden'
    par=np.c_[par,np.full(n,float(hidden))]
    if tag.startswith('ood')or tag=='load':par[:,0]=.0145+.004*h[:,0]
    if tag.startswith('ood')or tag=='gear':
        par[:,1]=35+65*h[:,1];par[:,2]=.007+.003*h[:,2]
    if tag.startswith('ood')or tag=='friction':
        par[:,4]=.11+.10*h[:,4];par[:,5]=3.5+2.*h[:,5]
    if tag.startswith('ood')or tag=='clock':
        par[:,6]=12+6*h[:,6];par[:,7]=3+3*h[:,7]
    par[:,6:8]=np.rint(par[:,6:8])
    # Exogenous controls, independent of hidden parameters. A release, rest and final ramp.
    turn=rng.choice([-1.,1.],n);pos=np.zeros((n,T));t=np.arange(T)
    begin=rng.integers(1,4,n)
    amp=U(.045,.125,n);freq=U(.09,.23,n)
    phase=U(-1,1,n);pre=U(.025,.105,n);off=rng.integers(25,35,n)
    end=rng.integers(39,46,n);peak=U(.012,.095,n)
    for i in range(n):
        ctrl=amp[i]*np.sin(freq[i]*t*2*np.pi+phase[i])*.63+pre[i]*np.sin(.22*t+.5)
        pos[i]=np.where((t>=begin[i])&(t<off[i]),ctrl,0.)
        pos[i,end[i]:]=turn[i]*np.linspace(.2,1,T-end[i])*peak[i]
    # All branch controls known in advance. Branch 3 shares first two actions with branch 1.
    z=np.arange(F)[None,:];scale=U(.018,.08,n)[:,None]*turn[:,None]
    plans=np.stack([np.zeros((n,F)), -scale*np.exp(-z/3.),
                    -1.65*scale*np.exp(-z/3.), -scale*np.exp(-z/3.)+scale*.82*((z>=2)&(z<5))],1)
    eps=rng.normal(size=(n,T,3))
    hist,fut=simulate(par[:,None].copy(),pos,plans,sub=4)
    y=hist[:,0,:,:3]
    packets=np.rint((y+eps*SIGMA)/UNIT)*UNIT
    valid=np.ones_like(packets)
    if tag=='drop':
        valid[:,16:20]=0.;valid[:,42:45,2]=0.;packets*=valid
    assert np.array_equal(fut[:,0,1,:2],fut[:,0,3,:2]) and np.isfinite(fut).all()
    return dict(commands=pos,rx=packets,valid=valid,plans=plans,truth=fut[:,0],params=par,observed=y)
def folder(tag):return H/'data'/(tag+'.npz')
def get(tag):
    meta=json.loads(folder(tag).with_suffix('.json').read_text())
    check(meta['version']==src() and meta['sha']==co.sha(folder(tag)) and meta['tag']==tag,'data stamp')
    with np.load(folder(tag),allow_pickle=False)as r:return {k:r[k] for k in r.files}
def make(tag):
    f=folder(tag)
    if f.with_suffix('.json').exists():get(tag);return
    d=proc(tag)
    co.save(f,**d);co.write(f.with_suffix('.json'),dict(tag=tag,version=src(),sha=co.sha(f)))
    print('READY',tag,len(d['truth']),flush=True)
if __name__=='__main__':
    import sys
    co.verify()
    for tag in sys.argv[1:]:
        assert tag in (*SPLIT,*STRESS)
        make(tag)
