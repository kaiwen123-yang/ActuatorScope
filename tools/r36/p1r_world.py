"""Time-consistent model-reference tapes. One physical update for logged and candidate commands."""
from pathlib import Path
import json,sys,time,ctypes as ct,hashlib,subprocess as sp,os,fcntl
from functools import lru_cache
import numpy as np,torch as t
import p1r_fit as fit
import p1r_data as d
from p1r_data import D,co,p
from p1h_bank import T
BASE=p.CPP
INERTIA=(.0038,.0055,.008,.011,.014,.017,.0198)
W=8
H=113
SOURCE=r"""
FN X step(Model p,X x,float prev,float u,float* out){
 X obs=x;
 for(int m=0;m<20;m++){
  for(int s=0;s<4;s++) x=advance(p,x,m<p.lag?prev:u,.00025f);
  if(m+1==20-p.rx)obs=x;
 }
 if(out){out[0]=obs.a;out[1]=obs.v;out[2]=obs.i;out[3]=x.q;out[4]=mesh(p,x);out[5]=x.i;}
 return x;
}
__global__ void replay(int n,int stride,float* params,float* cmds,float* plans,float* probes,float* out){
 int row=blockIdx.x*blockDim.x+threadIdx.x;
 if(row>=n*56)return;
 float* a=params+10*row;
 if(a[9]==0)return;
 Model p={a[0],a[1],a[2],a[3],a[4],a[5],int(a[6]+.5f),int(a[7]+.5f),a[8]};
 int i=row/56;
 X x={};float prior=0;
 float* o=out+row*stride*6;
 for(int k=0;k<160;k++){
  if(k==48)p.j=a[9];
  float u=cmds[i*160+k];
  x=step(p,x,prior,u,k<47?nullptr:o+6*(k-47));prior=u;
  if(k==79||k==111||k==159){
   int cut=k==79?0:(k==111?1:2);
   for(int b=0;b<4;b++){
    X copy=x;float prev=prior;
    for(int j=0;j<10;j++){
     int at=40*cut+10*b+j;float v=plans[i*120+at];
     copy=step(p,copy,prev,v,o+6*(113+at));prev=v;
    }
   }
   if(k==111&&probes){
    for(int action=0;action<3;action++){
     X middle=x;float prev=prior;
     float* dst=o+6*(233+44*action);
     for(int j=0;j<4;j++){
      float v=probes[i*12+4*action+j];
      middle=step(p,middle,prev,v,dst+j*6);prev=v;
     }
     for(int b=0;b<4;b++){
      X branch=middle;float last=prev;
      for(int j=0;j<10;j++){
       float v=plans[i*120+40+10*b+j];
       branch=step(p,branch,last,v,dst+6*(4+b*10+j));last=v;
      }
     }
    }
   }
  }
 }
}
extern "C" int run(int n,int stride,float* params,float* cmds,float* plans,float* probes,float* out,cudaStream_t s){
 replay<<<(n*56+127)/128,128,0,s>>>(n,stride,params,cmds,plans,probes,out);
 return int(cudaGetLastError());
}
"""
@lru_cache(None)
def lib(kind):
    p.CPP=BASE;fit.ph.init(kind)
    code=p.CPP.split('FN X record')[0]+SOURCE
    f=D/'tmp'/('world'+hashlib.sha256(code.encode()).hexdigest()[:12]+'.so')
    if not f.exists():
        src=f.with_suffix('.cu');src.write_text(code)
        arch='sm_'+''.join(map(str,t.cuda.get_device_capability()))
        tmp=f.with_suffix('.part')
        sp.run([os.getenv('NVCC','/usr/local/cuda/bin/nvcc'),'-arch='+arch,'--fmad=false','-Xcompiler','-fPIC',
                '-O3','-std=c++17','-shared',str(src),'-o',str(tmp)],check=True)
        tmp.replace(f)
    func=ct.CDLL(str(f)).run
    func.argtypes=[ct.c_int,ct.c_int]+[ct.c_void_p]*6;func.restype=ct.c_int
    return func
def sign():return [co.sha(__file__),*fit.signature('base'),*fit.signature('bend')]
def path(tag):return D/'world'/(tag+'.npz')
def load(tag):
    f=path(tag);r=json.loads(f.with_suffix('.json').read_text())
    assert r['source']==sign()and r['sha']==co.sha(f)and r['raw']==co.sha(d.path(tag))
    with np.load(f)as a:return {k:a[k]for k in a.files}
def bank(tag):
    a,b=[fit.load(k,tag)for k in ('base','bend')]
    kind=(b['score']<a['score']).astype(int)
    w={k:np.stack([a[k],b[k]],1)[np.arange(len(kind)),kind]for k in a}
    state=np.column_stack([w['coordinates']*2.-1,w['par'][:,0,8],kind,np.log1p(w['score'])]).astype('f')
    js=np.column_stack([w['par'][:,0,0],np.broadcast_to(INERTIA,(len(kind),7))]).astype('f')
    return kind,w['par'],w['mass'],js,state
def run(kind,par,prob,js,u,v,a=None):
    g=lib(kind);n=len(u);stride=233 if a is None else 365
    assert par.shape==(n,7,9)and prob.shape==(n,7)and js.shape==(n,8)and u.shape==(n,160)
    assert v.shape==(n,3,4,10)and (a is None or a.shape==(n,3,4))
    coeff=np.broadcast_to(par[:,None],(n,W,7,9))
    extra=np.where(prob[:,None,:]>0,js[:,:,None],0.)
    z=T(np.concatenate([coeff,extra[...,None]],-1))
    out=t.zeros((n,W,7,stride,6),device='cuda')
    args=[z,T(u),T(v),T(a)if a is not None else None,out]
    assert g(n,stride,*[k.data_ptr()if k is not None else None for k in args],
             t.cuda.current_stream().cuda_stream)==0
    return (out*T(prob)[:,None,:,None,None]).sum(2).cpu().numpy()
def generate(tag):
    f=path(tag)
    if f.with_suffix('.json').exists():load(tag);return
    obs=d.load(tag,['commands','plans']+(['probe']if tag=='probe'else []))
    u=obs['commands'];v=obs['plans'];n=len(v)
    family,params,mass,js,state=bank(tag)
    out=np.empty((n,W,365 if tag=='probe'else 233,6),'f')
    for side,k in enumerate(('base','bend')):
        indices=np.flatnonzero(family==side)
        for start in range(0,len(indices),512):
            r=indices[start:start+512]
            args=(k,params[r],mass[r],js[r])
            result=run(*args,u[r],v[r],obs['probe'][r]if tag=='probe'else None)
            out[r]=result
            if tag=='pilot':
                # Same sequence designated as future or continuation must agree at every step.
                plans=v[r].copy()
                plans[:,0,0]=u[r,80:90];plans[:,1,0]=u[r,112:122]
                noleak=run(*args,u[r],plans)
                np.testing.assert_array_equal(noleak[:,:,:113],result[:,:,:113])
                np.testing.assert_array_equal(noleak[:,:,113:123],result[:,:,33:43])
                np.testing.assert_array_equal(noleak[:,:,153:163],result[:,:,65:75])
    assert np.isfinite(out).all()
    history=out[:,:,:H];plan=out[:,:,H:233].reshape(n,W,3,4,10,6)
    np.testing.assert_array_equal(plan[:,:,:,1,:2],plan[:,:,:,3,:2])
    if tag in ('up','down'):
        np.testing.assert_array_equal(history[::2,:,:,0],history[1::2,:,:,0])
    extra={}
    if tag=='probe':
        u=out[:,:,233:].reshape(n,W,3,44,6)
        extra=dict(events=u[:,:,:,:4],suffix=u[:,:,:,4:].reshape(n,W,3,4,10,6))
    co.save(f,h=history,plan=plan,j=js,context=state,**extra)
    co.write(f.with_suffix('.json'),dict(sha=co.sha(f),source=sign(),raw=co.sha(d.path(tag))))
    print('WORLD',tag,n,flush=True)
def main():
    co.verify();t.set_num_threads(1)
    with (D/'state'/'world.lock').open('a')as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        for tag in d.ORDER:generate(tag)
        co.write(D/'state'/'world.json',dict(source=sign(),files={k:co.sha(path(k))for k in d.ORDER}))
if __name__=='__main__':main()
