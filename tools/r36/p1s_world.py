"""Eight transported inertia worlds and a local excitation experiment in eight mechanism directions.
All parameter perturbations start from one estimated state, never from teacher states."""
from pathlib import Path
from functools import lru_cache
import json,os,sys,time,fcntl,ctypes as ct,hashlib,subprocess as sp
import numpy as np,torch as t
import p1s_data as d
import p1s_fit as fit
import p1r_world as w
from p1s_data import co,D,p
from p1h_bank import T
EXPERIMENT=r"""
FN X measured(Model p,X x,const float *cmd,int frame){
 for(int i=0;i<20;i++){
   int tick=frame*20+i-p.lag;
   float u=tick<0?0.f:cmd[tick/20];
   for(int z=0;z<4;z++)x=advance(p,x,u,.00025f);
 }
 return x;
}
__global__ void tape(int n,const float* params,const float* cmds,X* xs){
 int row=blockIdx.x*blockDim.x+threadIdx.x;
 if(row>=n)return;
 const float* a=params+row*9;
 Model p={a[0],a[1],a[2],a[3],a[4],a[5],int(a[6]+.5f),0,a[8]};
 X x={};
 for(int k=0;k<160;k++){
  x=measured(p,x,cmds+160*row,k);
  if(k>=44)xs[116*row+k-44]=x;
 }
}
__global__ void perturb(int n,const float* params,const float* cmds,const X* xs,float* out){
 int i=blockIdx.x*blockDim.x+threadIdx.x;
 if(i>=n*112*16)return;
 int row=i/(112*16),k=(i/16)%112+48,kind=(i%16)/2;
 float sign=(i%2)?1.f:-1.f;
 const float* a=params+row*9;
 Model p={a[0],a[1],a[2],a[3],a[4],a[5],int(a[6]+.5f),0,a[8]};
 X x=xs[row*116+k-48]; // observed end of k-4; replay k-3,...,k
 if(kind==0)p.j*=1.f+.18f*sign;
 if(kind==1)p.f*=1.f+.28f*sign;
 if(kind==2)p.k*=1.f+.15f*sign;
 if(kind==3)p.g*=1.f+.20f*sign;
 if(kind==4){x.z+=sign*.20f;x.h+=sign*.14f;}
 if(kind==5)x.q+=.0013f*sign;
 if(kind==6)x.w+=.16f*sign;
 if(kind==7)p.lag+=int(sign);
 for(int frame=k-3;frame<=k;frame++)x=measured(p,x,cmds+row*160,frame);
 out[3*i]=x.a;out[3*i+1]=x.v;out[3*i+2]=x.i;
}
extern "C" int basis(int n,float* params,float* cmds,X* xs,float* result,cudaStream_t stream){
 tape<<<(n+127)/128,128,0,stream>>>(n,params,cmds,xs);
 perturb<<<(n*112*16+127)/128,128,0,stream>>>(n,params,cmds,xs,result);
 return int(cudaGetLastError());
}
"""
def signature():return [co.sha(__file__),co.sha(w.__file__),*fit.sign()]
def path(tag):return D/'world'/(tag+'.npz')
def load(tag):
    f=path(tag);r=json.loads(f.with_suffix('.json').read_text())
    assert r['code']==signature() and r['sha']==co.sha(f) and r['raw']==co.sha(d.path(tag))
    with np.load(f)as box:return {k:box[k]for k in box.files}
@lru_cache(None)
def kernel(kind):
    p.CPP=w.BASE;fit.legacy.ph.init(kind)
    src=p.CPP.split('FN X record')[0]+EXPERIMENT
    f=D/'tmp'/('basis_'+hashlib.sha256(src.encode()).hexdigest()[:12]+'.so')
    if not f.exists():
        code=f.with_suffix('.cu');code.write_text(src)
        arch='sm_'+''.join(map(str,t.cuda.get_device_capability()))
        out=f.with_suffix('.part')
        sp.run([os.getenv('NVCC','/usr/local/cuda/bin/nvcc'),'-arch='+arch,'--fmad=false','-Xcompiler','-fPIC',
             '-O3','-std=c++17','-shared',str(code),'-o',str(out)],check=True)
        out.replace(f)
    fn=ct.CDLL(str(f)).basis;fn.argtypes=[ct.c_int]+[ct.c_void_p]*5;fn.restype=ct.c_int
    return fn
def basis(kind,u,par,mass):
    n=len(u)
    i=mass.argmax(1);a=par[np.arange(n),i].copy();a[:,6]+=a[:,7];a[:,7]=0
    assert a.shape==(n,9) and u.shape==(n,160) and a[:,6].min()>=1 and a[:,6].max()<=24
    xs=t.empty((n,116,8),device='cuda')
    out=t.empty((n,112,8,2,3),device='cuda')
    args=[T(a),T(u),xs,out]
    assert kernel(kind)(n,*[x.data_ptr()for x in args],t.cuda.current_stream().cuda_stream)==0
    return (out[:,:,:,1]-out[:,:,:,0]).mul(.5).cpu().numpy(),xs[:,4:,[0,1,4]].cpu().numpy()
def run(kind,par,weight,j,cmd,plans):
    a=w.run(kind,par,weight,j,cmd,plans[:,:,:4])
    b=w.run(kind,par,weight,j,cmd,plans[:,:,4:])
    np.testing.assert_array_equal(a[:,:,:113],b[:,:,:113])
    future=np.concatenate([tmp[:,:,113:].reshape(len(a),8,3,4,10,6)for tmp in (a,b)],3)
    derivative,replay=basis(kind,cmd,par,weight)
    np.testing.assert_allclose(replay,a[:,0,1:113,:3],rtol=2.e-6,atol=3.e-6)
    return a[:,:,:113],future,derivative
def one(tag):
    f=path(tag)
    if f.with_suffix('.json').exists():load(tag);return
    obs=d.read(tag,['commands','plans'])
    u,v=obs['commands'],obs['plans'];n=len(u)
    family,par,mass,c=fit.pick(tag)
    j=np.column_stack([par[:,0,0],np.broadcast_to(w.INERTIA,(n,7))]).astype('f')
    h=np.empty((n,8,113,6),'f');fore=np.empty((n,8,3,8,10,6),'f')
    deriv=np.empty((n,112,8,3),'f')
    for ki,kind in enumerate(('base','bend')):
        ids=np.flatnonzero(family==ki)
        for i in range(0,len(ids),512):
            r=ids[i:i+512]
            h[r],fore[r],deriv[r]=run(kind,par[r],mass[r],j[r],u[r],v[r])
            if tag=='pilot':
                alt=u[r].copy();alt[:,94:]*=-2
                altv=v[r].copy();altv[:,0,0]=u[r,80:90]
                ha,fa,da=run(kind,par[r],mass[r],j[r],alt,altv)
                np.testing.assert_array_equal(ha[:,:,:47],h[r,:,:47])
                np.testing.assert_array_equal(da[:,:46],deriv[r,:46])
                np.testing.assert_array_equal(fa[:,:,0,0],h[r,:,33:43])
    assert all(np.isfinite(a).all()for a in (h,fore,deriv))
    np.testing.assert_array_equal(fore[:,:,:,1,:2],fore[:,:,:,3,:2])
    co.save(f,h=h,plan=fore,derivative=deriv,j=j,context=c)
    co.write(f.with_suffix('.json'),dict(sha=co.sha(f),code=signature(),raw=co.sha(d.path(tag)),
        fits=[co.sha(fit.path(k,tag))for k in ('base','bend')]))
    print('WORLD',tag,len(h),flush=True)
def main():
    co.verify();t.set_num_threads(1)
    with (D/'state'/'world.lock').open('a')as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        for k in d.ORDER:one(k)
        co.write(D/'state'/'world.json',dict(source=signature(),files={k:co.sha(path(k))for k in d.ORDER}))
if __name__=='__main__':main()
