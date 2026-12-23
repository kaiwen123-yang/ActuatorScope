"""Same registration as p1s_active, from the current causal state. No history reconstruction.
Input: one calibrated Stream, plus prospectively given interventions only.
"""
from functools import lru_cache
import os,sys,time,json,ctypes as ct,hashlib,fcntl,subprocess as sp
import numpy as np,torch as t
import p1s_stream as live
from p1s_stream import active,A,co,D,p,w,fit,tr,q,pred,bank
from p1s_active import raw,R,N,H
from p1s_world import EXPERIMENT,T
CORE=w.SOURCE.split('__global__ void replay')[0]+EXPERIMENT.split('__global__ void tape')[0]
DO=bank.EXTRA.split('  if(b==1)p.j=')[1].split('  float prev=')[0]
CORE+=r"""
__global__ void relative(const float *z,const float* js,const X *initial,const float *u,float *history,
   X *updated,float prev){
 int i=blockIdx.x*blockDim.x+threadIdx.x;
 if(i>=9*8*7)return;
 int row=i/56,m=(i/7)%8,q=i%7;
 const float* a=z+10*q;
 if(a[9]==0)return;
 Model p={js[m],a[1],a[2],a[3],a[4],a[5],int(a[6]+.5f),int(a[7]+.5f),a[8]};
 X x=initial[i%56];
 for(int j=0;j<16;j++){
   float cmd=u[row*16+j];
   x=step(p,x,prev,cmd,history+(i*16+j)*6);
   prev=cmd;
 }
 updated[i]=x;
}
__global__ void task(const float *z,const float* js,const X *updated,const float *u,const float *v,float *out){
 int i=blockIdx.x*blockDim.x+threadIdx.x;
 if(i>=9*8*56)return;
 int parent=i/56,slot=parent%8,row=parent/8,m=(i/7)%8,q=i%7;
 const float *a=z+10*q;
 if(a[9]==0)return;
 Model p={js[m],a[1],a[2],a[3],a[4],a[5],int(a[6]+.5f),int(a[7]+.5f),a[8]};
 X x=updated[row*56+i%56];
 float prev=u[row*16+15];
 for(int k=0;k<10;k++){
   float cmd=v[slot*10+k];
   x=step(p,x,prev,cmd,out+(i*10+k)*6);prev=cmd;
 }
}
__global__ void local(int main,const float *z,const X *initial,const float *u,float *out,float prev){
 int i=blockIdx.x*blockDim.x+threadIdx.x;
 if(i>=9*9)return;
 int row=i/9,b=i%9;
 const float *a=z+10*main;
 Model p={a[0],a[1],a[2],a[3],a[4],a[5],int(a[6]+.5f),int(a[7]+.5f),a[8]};
 X x=initial[main];
 if(b==1)p.j="""+DO+r"""
 for(int j=0;j<16;j++){
   float cmd=u[row*16+j];
   x=step(p,x,prev,cmd,out+(i*16+j)*6);prev=cmd;
 }
}
__global__ void spin(int main,const float *z,const X *state,const float *u,X* tape){
 int row=blockIdx.x*blockDim.x+threadIdx.x;
 if(row>=9)return;
 const float *a=z+main*10;
 Model p={a[0],a[1],a[2],a[3],a[4],a[5],int(a[6]+a[7]+.5f),0,a[8]};
 for(int i=0;i<4;i++)tape[row*16+i]=state[i];
 X x=state[3];
 for(int k=0;k<12;k++){
   x=measured(p,x,u+row*21,k+5);
   tape[row*16+k+4]=x;
 }
}
__global__ void short_response(int main,const float *z,const X *tape,const float *u,float *result){
 int i=blockIdx.x*blockDim.x+threadIdx.x;
 if(i>=9*16*16)return;
 int row=i/256,k=(i/16)%16,kind=(i%16)/2;
 const float *a=z+main*10;
 Model p={a[0],a[1],a[2],a[3],a[4],a[5],int(a[6]+a[7]+.5f),0,a[8]};
 X x=tape[row*16+k];
 float sign=(i%2)?1.f:-1.f;
 if(kind==0)p.j*=1.f+.18f*sign;
 if(kind==1)p.f*=1.f+.28f*sign;
 if(kind==2)p.k*=1.f+.15f*sign;
 if(kind==3)p.g*=1.f+.20f*sign;
 if(kind==4){x.z+=sign*.20f;x.h+=sign*.14f;}
 if(kind==5)x.q+=.0013f*sign;
 if(kind==6)x.w+=.16f*sign;
 if(kind==7)p.lag+=int(sign);
 for(int j=k+2;j<=k+5;j++)x=measured(p,x,u+row*21,j);
 result[i*3]=x.a;result[i*3+1]=x.v;result[i*3+2]=x.i;
}
extern "C" int expand(int main,float previous,const float *z,const float *js,const X *initial,const X *observation,
   const float *u,const float *v,const float *prefix,X *mid,X *tape,float *history,float *plan,float *response,
   float *derivative,cudaStream_t stream){
   relative<<<4,128,0,stream>>>(z,js,initial,u,history,mid,previous);
   task<<<32,128,0,stream>>>(z,js,mid,u,v,plan);
   local<<<1,128,0,stream>>>(main,z,initial,u,response,previous);
   spin<<<1,32,0,stream>>>(main,z,observation,prefix,tape);
   short_response<<<18,128,0,stream>>>(main,z,tape,prefix,derivative);
   return int(cudaGetLastError());
}
"""
@lru_cache(None)
def kernel(kind):
    p.CPP=w.BASE;fit.legacy.ph.init(kind)
    src=p.CPP.split('FN X record')[0]+CORE
    f=D/'tmp'/('extend_'+hashlib.sha256(src.encode()).hexdigest()[:16]+'.so')
    if not f.exists():
        code=f.with_suffix('.cu');code.write_text(src)
        arch='sm_'+''.join(map(str,t.cuda.get_device_capability()))
        tmp=f.with_suffix('.part')
        sp.run([os.getenv('NVCC','/usr/local/cuda/bin/nvcc'),'-arch='+arch,'--fmad=false','-Xcompiler','-fPIC',
          '-O3','-std=c++17','-shared',str(code),'-o',str(tmp)],check=True)
        tmp.replace(f)
    fn=ct.CDLL(str(f)).expand
    fn.argtypes=[ct.c_int,ct.c_float]+[ct.c_void_p]*14
    fn.restype=ct.c_int
    return fn
@t.inference_mode()
def expand(s,pulses,plans):
    if s.pending is not None:raise RuntimeError('Supply pending measurement first')
    u=live.valid(pulses,(9,16));v=live.valid(plans,(8,10))
    first=np.column_stack([np.broadcast_to(s.buffer,(9,5)),u])
    fn=kernel(('base','bend')[int(s.cal['family'][0])])
    make=lambda *shape:t.empty(shape,device='cuda',dtype=t.float32)
    mid=make(9,8,7,8);tape=make(9,16,8)
    history=make(9,8,7,16,6).zero_()
    task=make(9,8,8,7,10,6).zero_()
    a=make(9,9,16,6);S=make(9,16,8,2,3)
    z=T(s.params)
    args=[z,T(s.j),T(s.physical),T(s.tape),T(u),T(v),T(first),mid,tape,history,task,a,S]
    assert fn(int(s.params[:,9].argmax()),float(s.prev),*[v.data_ptr()for v in args],t.cuda.current_stream().cuda_stream)==0
    weights=z[:,9,None,None]
    h=(history*weights).sum(2).transpose(1,2)
    branches=(task*weights).sum(3).transpose(2,3)
    imagined=h[:,None,:,0,:]+(a-a[:,:1])
    derivative=(S[:,:,:,1]-S[:,:,:,0])*.5
    return dict(cost=s.cost,weight=s.mass,Q=s.info,j=s.j,pulses=u[None],plans=v[None],planned=branches.cpu().numpy()[None],
          worlds=h.cpu().numpy()[None],imagined=imagined.cpu().numpy()[None],derivative=derivative.cpu().numpy()[None])
@t.inference_mode()
def suggest(s,net,pulses,plans,locks):
    # net may be a GPU copy with exactly the same weights.
    x=expand(s,pulses,plans)
    state=tuple(z.to(next(net.parameters()).device)for z in s.state)
    y,r,cmd=active.continuation(net,x,state,active.hypothesize(x['imagined']),0)
    front=active.reduce_front(x['imagined'],y,r,cmd,locks)
    return int(front['locked_joint'][0]),front
def now():return time.perf_counter_ns()/1e6
def main(mode):
    co.verify();tr.setup()
    spec=q.spec(mode)
    frozen=pred.cert(spec)
    cpu=tr.load(spec,'cpu')
    gpu=tr.load(spec)
    tag='demo';vis=raw.visible(tag);cal=raw.load('fit',tag,bank.fit_sign())
    first=raw.load('decision',active.uid(spec,tag),active.version(spec,tag))
    reference=bank.get(tag)
    locks=active.policy_lock(spec);cases=[]
    # Both physical families and both proposals if present.
    ids=np.unique(np.concatenate([np.arange(4),*[np.flatnonzero(cal['family']==j)[:2]for j in (0,1)],
                                  np.flatnonzero(first['locked_joint']!=0)[:2]]))
    for idx in ids:
        u,x,probe,cmd=(vis[k][idx]for k in ('commands','rx','pulses','plans'))
        s=live.Stream(cpu,u[:48],x[:48],pred.read(pred.calibrator(spec))['locks'],{k:v[idx:idx+1]for k,v in cal.items()})
        for j in range(48,144):s.predict(u[j]);s.consume(x[j])
        prestates=[a.clone()for a in s.state];phys=s.physical.copy()
        proposals=expand(s,probe,cmd);gap={}
        for key,v in proposals.items():
            z=reference[key][idx:idx+1]
            np.testing.assert_allclose(v,z,rtol=2.e-5,atol=2.e-5)
            gap[key]=float(abs(v-z).max())
        times=[]
        for _ in range(6):
            start=now()
            k,r=suggest(s,gpu,probe,cmd,locks)
            times.append(now()-start)
        for a,b in zip(prestates,s.state):t.testing.assert_close(a,b,rtol=0,atol=0)
        np.testing.assert_array_equal(phys,s.physical)
        f=int(first['locked_joint'][idx])
        v=float(abs(r['info'][0]-first['info'][idx]).max())
        print(mode,int(idx),f,k,v,'median_ms',float(np.median(times[1:])),flush=True)
        cases.append(dict(row=int(idx),selected=k,batch=f,information_difference=v,reuse_errors=gap,ms=times[1:]))
    co.write(D/'reports'/('reuse_'+mode+'.json'),dict(source=[co.sha(__file__),*live.signature()],seed=4911,
        weight=frozen['weight'],scope='D57 GPU with concurrent jobs; optional diagnostic only',cases=cases))
if __name__=='__main__':main(sys.argv[1])
