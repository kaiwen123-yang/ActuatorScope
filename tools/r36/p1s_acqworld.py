"""Construct only from a common history and publicly specified commands.
The nine simulated explanations are NOT the five actual counterfactual teacher arms.
"""
import os,sys,ctypes as ct,subprocess as sp,fcntl,json,hashlib
from functools import lru_cache
import numpy as np,torch as t
import p1s_acqdata as raw
import p1s_ident as A
from p1s_ident import world as W
from p1s_world import w,fit,T as cuda
from p1s_acqdata import ROOTS,D,R,T,H,N,p,co
K=9
WEIGHT=np.array([.2]+[.1]*8)
def sign():return [co.sha(__file__),*A.sign(),*raw.source()]
def get(tag):
    return raw.load('surrogate',tag,sign())
def fit_sign():return [co.sha(__file__),*fit.sign(),*raw.source()]
def calibrate(u,rx):
    assert u.shape==(len(u),48)and rx.shape==(len(u),48,3)
    records=[]
    for kind in ('base','bend'):
        p.CPP=w.BASE
        fit.legacy.ph.init(kind)
        stack=[]
        for i in range(0,len(u),512):
            out=fit.legacy.estimate(dict(commands=u[i:i+512],rx=rx[i:i+512]))
            stack.append({k:a.cpu().numpy()for k,a in out.items()})
        records.append({k:np.concatenate([z[k]for z in stack])for k in stack[0]})
    a,b=records
    family=(a['score']>b['score']).astype('i')
    r={k:np.stack([a[k],b[k]],1)[np.arange(len(u)),family]for k in a}
    c=np.column_stack([2*r['coordinates']-1,r['par'][:,0,8],family,np.log1p(r['score'])]).astype('f')
    j=np.column_stack([r['par'][:,0,0],np.broadcast_to(w.INERTIA,(len(u),7))]).astype('f')
    return dict(family=family,par=r['par'],mass=r['mass'],j=j,context=c)
EXTRA=w.SOURCE.split('__global__ void replay')[0]+r"""
__global__ void prefix(int n,const float *param,const float *u,X *x0){
  int r=blockIdx.x*blockDim.x+threadIdx.x;
  if(r>=n)return;
  const float *a=param+r*9;
  Model p={a[0],a[1],a[2],a[3],a[4],a[5],int(a[6]+.5f),int(a[7]+.5f),a[8]};
  X x={};float prev=0;
  for(int k=0;k<144;k++){
    float y=u[r*160+k];
    x=step(p,x,prev,y,nullptr);prev=y;
  }
  x0[r]=x;
}
__global__ void options(int n,const float *param,const float *u,const X *x0,float *result){
  int i=blockIdx.x*blockDim.x+threadIdx.x;
  if(i>=9*n)return;
  int r=i/9,b=i%9;
  const float *a=param+r*9;
  Model p={a[0],a[1],a[2],a[3],a[4],a[5],int(a[6]+.5f),int(a[7]+.5f),a[8]};
  X x=x0[r];
  if(b==1)p.j=.005f;
  if(b==2)p.j=.017f;
  if(b==3){p.f*=.55f;p.l*=1.8f;}
  if(b==4){p.f*=1.8f;p.l*=.55f;}
  if(b==5){p.k*=.65f;p.g*=1.54f;}
  if(b==6){p.k*=1.4f;p.g*=.71f;}
  if(b==7||b==8){
     float sign=b==7?1.f:-1.f;
     x.q+=sign*.0013f;x.z+=sign*.19f;x.h+=sign*.14f;
  }
  float prev=u[r*160+143];
  for(int j=0;j<16;j++){
    float cmd=u[r*160+144+j];
    x=step(p,x,prev,cmd,result+(i*16+j)*6);prev=cmd;
  }
}
extern "C" int simulate(int n,float* param,float* u,X* x,float *out,cudaStream_t stream){
  prefix<<<(n+127)/128,128,0,stream>>>(n,param,u,x);
  options<<<(9*n+127)/128,128,0,stream>>>(n,param,u,x,out);
  return int(cudaGetLastError());
}
"""
@lru_cache(None)
def lib(kind):
    p.CPP=w.BASE;fit.legacy.ph.init(kind)
    code=p.CPP.split('FN X record')[0]+EXTRA
    f=D/'tmp'/('surrogate'+hashlib.sha256(code.encode()).hexdigest()[:14]+'.so')
    if not f.exists():
        src=f.with_suffix('.cu');src.write_text(code)
        arch='sm_'+''.join(map(str,t.cuda.get_device_capability()))
        tmp=f.with_suffix('.part')
        sp.run([os.getenv('NVCC','/usr/local/cuda/bin/nvcc'),'-arch='+arch,'--fmad=false','-Xcompiler','-fPIC',
          '-O3','-std=c++17','-shared',str(src),'-o',str(tmp)],check=True)
        tmp.replace(f)
    fn=ct.CDLL(str(f)).simulate;fn.argtypes=[ct.c_int]+[ct.c_void_p]*5;fn.restype=ct.c_int
    return fn
def hypothesis(kind,u,param,mass,nominal):
    fn=lib(kind);n=len(u)
    v=param[np.arange(n),mass.argmax(1)]
    tape=t.empty((n,8),device='cuda');out=t.empty((n,K,H,6),device='cuda')
    args=[cuda(v),cuda(u),tape,out]
    assert fn(n,*[a.data_ptr()for a in args],t.cuda.current_stream().cuda_stream)==0
    response=out.cpu().numpy()
    result=nominal[:,None]+(response-response[:,:1])
    np.testing.assert_array_equal(result[:,0],nominal)
    return result
def build(vis,cal):
    assert set(vis)=={'commands','rx','pulses','plans'}
    n=len(vis['commands'])
    u=np.concatenate([np.repeat(vis['commands'][:,None],N,1),vis['pulses']],2).reshape(-1,160)
    v=np.broadcast_to(vis['plans'][:,None,None],(n,N,3,8,10)).reshape(-1,3,8,10)
    # For each planned prefix precompute a trajectory and its shadows. No posterior feedback.
    first=np.empty((n,96,8,6),'f');info=np.empty((n,96,8,3),'f')
    exposure=np.empty((n,N,H,8,6),'f')
    deriv=np.empty((n,N,H,8,3),'f')
    menu=np.empty((n,N,8,10,8,6),'f')
    imagined=np.empty((n,N,K,H,6),'f')
    for j,kind in enumerate(('base','bend')):
        ids=np.flatnonzero(cal['family']==j)
        for k in range(0,len(ids),48):
            rows=ids[k:k+48]
            obj=np.repeat(rows,N);idx=obj*N+np.tile(np.arange(N),len(rows))
            par,mass,js=(cal[q][obj]for q in ('par','mass','j'))
            a,f,g=W.run(kind,par,mass,js,u[idx],v[idx])
            h=a[:,:,1:].transpose(0,2,1,3)
            np.testing.assert_array_equal(h[:,:96],np.repeat(h[::N,:96],N,0))
            np.testing.assert_array_equal(g[:,:96],np.repeat(g[::N,:96],N,0))
            first[rows]=h[::N,:96];info[rows]=g[::N,:96]
            exposure[rows]=h[:,96:].reshape(-1,N,H,8,6)
            deriv[rows]=g[:,96:].reshape(-1,N,H,8,3)
            menu[rows]=f[:,:,2].transpose(0,2,3,1,4).reshape(-1,N,8,10,8,6)
            imagined[rows]=hypothesis(kind,u[idx],par,mass,h[:,96:,0]).reshape(-1,N,K,H,6)
    x,o,prob,cost,Q=A.assemble(vis['commands'][:,48:],vis['rx'][:,48:],first,cal['j'],info)
    np.testing.assert_array_equal(exposure[:,3,:7],exposure[:,0,:7])
    np.testing.assert_array_equal(imagined[:,3,:,:7],imagined[:,0,:,:7])
    np.testing.assert_array_equal(menu[:,:,1,:2],menu[:,:,3,:2])
    return dict(prior=x,event=o,context=cal['context'],j=cal['j'],cost=cost,Q=Q,weight=prob[:,-1],
        worlds=exposure,derivative=deriv,planned=menu,imagined=imagined,pulses=vis['pulses'],plans=vis['plans'])
def main():
    co.verify()
    t.set_num_threads(1)
    with (R/'state'/'surrogate.lock').open('a')as lk:
        fcntl.flock(lk,fcntl.LOCK_EX|fcntl.LOCK_NB)
        for tag in ROOTS:
            vis=raw.visible(tag)
            if not (R/'fit'/(tag+'.json')).exists():
                raw.save('fit',tag,fit_sign(),**calibrate(vis['commands'][:,:48],vis['rx'][:,:48]))
            cal=raw.load('fit',tag,fit_sign())
            if not (R/'surrogate'/(tag+'.json')).exists():
                raw.save('surrogate',tag,sign(),**build(vis,cal))
            a=get(tag)
            print('SURROGATE',tag,a['imagined'].shape,a['planned'].shape,flush=True)
        co.write(R/'state'/'surrogate.json',dict(source=sign(),hashes={tag:co.sha(R/'surrogate'/(tag+'.npz'))for tag in ROOTS}))
if __name__=='__main__':main()
