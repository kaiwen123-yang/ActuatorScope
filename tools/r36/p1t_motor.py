"""P1T profiled actuator. Single equivalent clock during observation, compatible allocations during prediction.
A reduced two-memory constitutive family, intentionally missing the teacher's third friction state and
the exact relationship between load, pressure sensitivity and dry friction.
"""
import os,ctypes as ct,sys,fcntl,hashlib,time,subprocess as sp
from functools import lru_cache
import numpy as np,torch as t
import p1t_fit as fit
from p1t_fit import d,co,D,s
from p1s_world import T
# J, k, half-gap, damping, dry magnitude, release, slow fraction, asymmetric gap, cubic hardening,
# pressure/friction coefficient, pole, saturation, quadratic drag, total delay (ms)
LOW=(.003,26.,.0002,.05,.009,.015,0.,-.40,0.,0.,60.,1.5,0.,1.)
HIGH=(.0215,203.,.012,.45,.30,7.,.94,.40,1.08,1.45,151.,2.95,.028,24.)
SIGMA=(.00115,.036,.029)
COUNT=14
CXX=r"""
#include <cuda_runtime.h>
#define FN __forceinline__ __device__
struct X {float a,v,q,w,i,r,z,h;};
struct M {float j,k,b,c,f,l,eta,bias,hard,coupling,pole,limit,drag,lag;};
FN float bound(float x,float a,float b){return fminf(b,fmaxf(a,x));}
FN float torque(M p,X x){
  float raw=x.a-x.q;
  float d=raw-bound(raw,-p.b*(1.f-p.bias),p.b*(1.f+p.bias));
  float hard=1.f+p.hard*fminf(4.f,1.e4f*d*d);
  return p.k*d*hard+p.c*fminf(1.f,fabsf(d)/.0006f)*(x.v-x.w);
}
FN X add(X a,X b,float s){
  return {a.a+s*b.a,a.v+s*b.v,a.q+s*b.q,a.w+s*b.w,
      a.i+s*b.i,a.r+s*b.r,a.z+s*b.z,a.h+s*b.h};
}
FN X rhs(M p,X x,float u){
  float tau=torque(p,x),absw=fabsf(x.w);
  float dry=p.f*(x.z+p.eta*(x.h-x.z))*(1.f+p.coupling*fminf(2.f,fabsf(tau)));
  float request=(22.f*(x.r-x.a)-.17f*x.v)/.6f;
  float rel=p.l/(1.f+100.f*x.w*x.w);
  return {x.v,(.6f*x.i-tau-.025f*x.v)/.00145f,
    x.w,(tau-.055f*x.w-dry-p.drag*absw*x.w)/p.j,
    800.f*(bound(request,-p.limit,p.limit)-x.i)-12.f*x.v,p.pole*(u-x.r),
    (x.w-absw*x.z)/.014f-rel*x.z,(x.w-absw*x.h)/.045f-.13f*rel*x.h};
}
FN X tick(M p,X x,float u,int sub){
  float dt=.001f/sub;
  for(int k=0;k<sub;k++){
    X half=add(x,rhs(p,x,u),.5f*dt);
    x=add(x,rhs(p,half,u),dt);
  }
  return x;
}
FN X advance(M p,X x,float earlier,float previous,float u,int sub){
  int lag=int(p.lag+.5f);
  for(int i=0;i<20;i++){
    float cmd=i>=lag?u:(i+20>=lag?previous:earlier);
    x=tick(p,x,cmd,sub);
  }
  return x;
}
FN X frame(M p,X x,const float *cmd,int k,int sub){
  return advance(p,x,k>=2?cmd[k-2]:0.f,k>=1?cmd[k-1]:0.f,cmd[k],sub);
}
FN void project(M p,X x,float previous,float u,float *value){
  // x is the source-time state. Integrate forward only on commands that have already arrived.
  // If total lag is L, allowable rx=0..6 ms with tx=L-rx in [1,18] ms.
  int lag=int(p.lag+.5f);
  int start=max(0,lag-18),last=min(6,lag-1);
  float q=0.f,i=0.f,tau=0.f;int count=0;
  value[0]=x.a;value[1]=x.v;value[2]=x.i;
  for(int j=0;j<=last;j++){
    if(j>=start){q+=x.q;i+=x.i;tau+=torque(p,x);count++;}
    if(j<last)x=tick(p,x,j+20>=lag?u:previous,4);
  }
  value[3]=q/count;value[4]=tau/count;value[5]=i/count;
}
"""
SHOOT=r"""
__global__ void first(int n,int width,int sub,const M *p,const float *cmd,float *result){
 int row=blockIdx.x*blockDim.x+threadIdx.x;
 if(row>=n*width)return;
 X x={};M a=p[row];const float *u=cmd+(row/width)*48;
 for(int k=0;k<48;k++){
    x=frame(a,x,u,k,sub);
    float *out=result+3*(48*row+k);
    out[0]=x.a;out[1]=x.v;out[2]=x.i;
 }
}
extern "C" int run(int n,int width,int sub,const M *p,const float *cmd,float *result,cudaStream_t stream){
 first<<<(n*width+127)/128,128,0,stream>>>(n,width,sub,p,cmd,result);
 return int(cudaGetLastError());
}
"""
def source():return [co.sha(__file__),*fit.sign()]
def signature(k):return [d.rawsha(k),*fit.stamp(k),*source()]
def read(k):return d.get('refine',k,signature(k))
@lru_cache(None)
def compile_lib(code,title):
    path=D/'scratch'/(title+'_'+hashlib.sha256(code.encode()).hexdigest()[:14]+'.so')
    with (D/'state'/'build.lock').open('a')as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        if not path.exists():
            src=path.with_suffix('.cu');src.write_text(code)
            arch='sm_'+''.join(map(str,t.cuda.get_device_capability()))
            tmp=path.with_suffix('.part')
            sp.run([os.getenv('NVCC','/usr/local/cuda/bin/nvcc'),'-arch='+arch,'--fmad=false','-Xcompiler','-fPIC',
              '-O3','-std=c++17','-shared',str(src),'-o',str(tmp)],check=True)
            tmp.replace(path)
    return ct.CDLL(str(path))
@lru_cache(None)
def shoot():
    fn=compile_lib(CXX+SHOOT,'fit').run
    fn.argtypes=[ct.c_int]*3+[ct.c_void_p]*4;fn.restype=ct.c_int
    return fn
def decode(v):
    par=T(LOW)+v*(T(HIGH)-T(LOW))
    par[...,13]=par[...,13].round()
    return par.contiguous()
def observe(par,u,sub=3):
    n,width,count=par.shape
    assert count==COUNT and u.shape==(n,48)and sub in (2,3,4)
    y=t.empty((n,width,48,3),device='cuda')
    op=shoot()
    assert op(n,width,sub,par.data_ptr(),u.data_ptr(),y.data_ptr(),t.cuda.current_stream().cuda_stream)==0
    return y
def start(cal):
    a=cal['par'][:,0]
    flag=cal['family'].astype('f')
    lag=a[:,6]+a[:,7]
    base=np.column_stack([a[:,:6],a[:,8],0.*lag,.35*flag,.40*flag,120.-24.*flag,2.6-.45*flag,0.*lag,lag])
    return ((T(base)-T(LOW))/(T(HIGH)-T(LOW))).clamp(0.,1.)
@t.inference_mode()
def refine(cal,commands,rx):
    u=T(commands);y=T(rx)
    baseline=start(cal)
    n=len(y)
    assert u.shape==(n,48)and y.shape==(n,48,3)
    prior=baseline[:,None]
    # Two physically plausible starting points: warm family and an opposite dead-zone asymmetry.
    x=prior.repeat(1,2,1)
    x[:,0,7]=.32;x[:,1,7]=.68
    x[:,:,12]=.12
    v=T(SIGMA)
    penalty=T([.30,.16,.14,.05,.06,.014,.015,.02,.055,.02,.10,.05,.035,.18])
    def error(z,sub):return (observe(decode(z),u,sub)-y[:,None])/v
    def score(z,e):return t.log1p(.25*e.square()).mean((-1,-2))+((z-prior).square()*penalty).sum(-1)
    def pick(z,sub):
        b=z.shape[1]
        flat=z.flatten(1,2)
        loss=score(flat,error(flat,sub)).reshape(n,b,-1)
        i=loss.argmin(2)
        return z[t.arange(n,device='cuda')[:,None],t.arange(b,device='cuda'),i]
    eye=t.eye(COUNT,device='cuda')[:13]
    delta=t.zeros((5,COUNT),device='cuda');delta[:,13]=T([0.,1.,-1.,2.,-2.])/23.
    for step,eps in enumerate((.035,.021,.014,.008,.005,.003,.0018)):
        sub=3 if step<4 else 4
        x=pick((x[:,:,None]+delta).clamp(0,1),sub)
        stencil=t.cat((eye*eps,-eye*eps,t.zeros_like(eye[:1])))
        points=(x[:,:,None]+stencil).clamp(0,1)
        data=error(points.flatten(1,2),sub).reshape(n,2,27,144)
        width=(points[:,:,:13,:13]-points[:,:,13:26,:13]).diagonal(dim1=-2,dim2=-1)
        J=(data[:,:,:13]-data[:,:,13:26])/width[...,None].clamp(min=1e-6)
        res=data[:,:,26]
        w=J/(1.+.25*res[:,:,None].square())
        # Quadratic step in physical coordinates, accounting for sparse excitation in saturation/drag.
        gram=w@J.transpose(-1,-2)+t.diag(576.*penalty[:13]+8.)
        right=(w@res[...,None]).squeeze(-1)+576.*penalty[:13]*(x[:,:,:13]-prior[:,:,:13])
        dx=t.linalg.solve_ex(gram,right[...,None]).result.squeeze(-1).clamp(-.26,.26)
        dx=t.cat([dx,t.zeros_like(x[:,:,13:])],2)
        x=pick((x[:,:,None]-dx[:,:,None]*T([0.,.28,.58,1.])[None,None,:,None]).clamp(0,1),sub)
    opts=t.cat((prior,x),1)
    E=error(opts,4)
    values=score(opts,E)
    best=values.argmin(1)
    rows=t.arange(n,device='cuda')
    ret=dict(param=decode(opts[rows,best]),normalized=opts[rows,best],score=values[rows,best],
        old=values[:,0],which=best,residual=(E[rows,best].square().mean(1)).sqrt())
    return {k:v.cpu().numpy()for k,v in ret.items()}
def setup():
    co.verify();t.set_num_threads(1);t.cuda.set_per_process_memory_fraction(.082)
    t.backends.cuda.matmul.allow_tf32=False;t.backends.cudnn.allow_tf32=False
def one(k):
    if d.file('refine',k).with_suffix('.json').exists():read(k);return
    obs=d.read(k,['commands','rx'])
    c=fit.calibrated(k)
    parts=[]
    for i in range(0,len(obs['rx']),512):
        sub=slice(i,i+512)
        cal={k:y[sub]for k,y in c.items()}
        x=refine(cal,obs['commands'][sub,:48],obs['rx'][sub,:48])
        parts.append(x)
    values={k:np.concatenate([a[k]for a in parts])for k in parts[0]}
    assert np.all(values['score']<=values['old']+1.e-7)
    if k in d.STRESS:
        for name,z in values.items():np.testing.assert_allclose(z[::2],z[1::2],atol=1e-5,rtol=1e-5)
    d.save('refine',k,signature(k),**values)
    print('REFINE',k,len(values['score']),float(values['old'].mean()),float(values['score'].mean()),
          float((values['which']==0).mean()),time.strftime('%T'),flush=True)
def order():return ('pilot','valid',*s.TRAIN,*d.ADD,'cal','check',*d.TEST)
def main(follow):
    setup()
    with (D/'state'/'refine.lock').open('a')as lk:
        fcntl.flock(lk,fcntl.LOCK_EX|fcntl.LOCK_NB)
        for k in order():
            if k not in s.TRAIN:
                f=d.file('calibration',k).with_suffix('.json')
                while not f.exists():
                    if not follow or (sp.run(['tmux','has-session','-t','as-p1tfit'],capture_output=True).returncode and not f.exists()):raise RuntimeError(k)
                    time.sleep(7)
            one(k)
        co.write(D/'state'/'refine.json',dict(code=source(),hashes={k:d.digest('refine',k)for k in order()}))
if __name__=='__main__':main('follow'in sys.argv)
