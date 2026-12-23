"""P1S streaming API. One-time CUDA fit, then single-history CPU propagation.
No simulator, true state, mechanism labels, actual future, or competing packet buffer is required.
"""
from pathlib import Path
from functools import lru_cache
import os,ctypes as ct,fcntl,hashlib,time,subprocess as sp,json,sys
import numpy as np,torch as t
import p1s_active as active
from p1s_active import tr,D,co,A,bank,C,SCALE,q,pred
from p1s_world import w,fit,EXPERIMENT,p

# Use precisely the midpoint update of the batched reference for the streaming comparison.
# The independent RK4 teacher in p1s_data.py is not called.
STREAM=w.SOURCE.split('__global__ void replay')[0]+EXPERIMENT.split('__global__ void tape')[0]+r"""
extern "C" void forward(int width,int frames,int commit,int anchor,
 float *z,float *js,X *state,float previous,const float *u,float *result){
  for(int i=0;i<8;i++){
   for(int h=0;h<7;h++){
    float *a=z+10*h;if(a[9]==0)continue;
    Model p={anchor?a[0]:js[i],a[1],a[2],a[3],a[4],a[5],int(a[6]+.5f),int(a[7]+.5f),a[8]};
    for(int b=0;b<width;b++){
      X x=state[i*7+h];float prev=previous;
      for(int j=0;j<frames;j++){
        float val[6],v=u[b*frames+j];
        x=step(p,x,prev,v,val);prev=v;
        for(int c=0;c<6;c++)result[((b*frames+j)*8+i)*6+c]+=val[c]*a[9];
      }
      if(commit)state[i*7+h]=x;
    }
   }
  }
}
extern "C" void sensitivity(int start,const float *a,X *tape,const float *cmd,float *out){
  Model p={a[0],a[1],a[2],a[3],a[4],a[5],int(a[6]+a[7]+.5f),0,a[8]};
  if(start){
    X x={};
    for(int k=0;k<48;k++){
      x=measured(p,x,cmd,k);
      if(k>=44)tape[k-44]=x;
    }
    return;
  }
  X xnext=measured(p,tape[3],cmd,5);
  for(int i=0;i<16;i++){
    int kind=i/2;float sign=(i%2)?1.f:-1.f;
    Model local=p;X x=tape[0];
    if(kind==0)local.j*=1.f+.18f*sign;
    if(kind==1)local.f*=1.f+.28f*sign;
    if(kind==2)local.k*=1.f+.15f*sign;
    if(kind==3)local.g*=1.f+.20f*sign;
    if(kind==4){x.z+=sign*.20f;x.h+=sign*.14f;}
    if(kind==5)x.q+=.0013f*sign;
    if(kind==6)x.w+=.16f*sign;
    if(kind==7)local.lag+=int(sign);
    for(int k=2;k<=5;k++)x=measured(local,x,cmd,k);
    out[i*3]=x.a;out[i*3+1]=x.v;out[i*3+2]=x.i;
  }
  for(int i=0;i<3;i++)tape[i]=tape[i+1];
  tape[3]=xnext;
}
"""
VECTOR=r"""
namespace batch {
FN R gather(const float *x,int s) {
 return R{x[0],x[s],x[2*s],x[3*s],x[4*s],x[5*s],x[6*s],x[7*s]};
}
extern "C" void accelerate(int width,int frames,int commit,int anchor,
 float *z,float *js,float *state,float previous,const float *u,float *result) {
  for(int h=0;h<7;h++){
   float *a=z+10*h;if(a[9]==0)continue;
   Model p={anchor?V(a[0]):gather(js,1),V(a[1]),V(a[2]),V(a[3]),V(a[4]),V(a[5]),
            int(a[6]+.5f),int(a[7]+.5f),V(a[8])};
   float *q=state+h*8;
   X s={gather(q,56),gather(q+1,56),gather(q+2,56),gather(q+3,56),gather(q+4,56),gather(q+5,56),gather(q+6,56),gather(q+7,56)};
   for(int b=0;b<width;b++){
     X x=s;R prev=V(previous);
     for(int j=0;j<frames;j++){
        R v=V(u[b*frames+j]);X obs=x;
        for(int m=0;m<20;m++){
         for(int k=0;k<4;k++)x=advance(p,x,m<p.lag?prev:v,V(.00025f));
         if(m+1==20-p.rx)obs=x;
        }
        R val[6]={obs.a,obs.v,obs.i,x.q,mesh(p,x),x.i};
        for(int i=0;i<8;i++)for(int c=0;c<6;c++)result[((b*frames+j)*8+i)*6+c]+=val[c][i]*a[9];
        prev=v;
     }
     if(commit){
       R last[8]={x.a,x.v,x.q,x.w,x.i,x.r,x.z,x.h};
       for(int i=0;i<8;i++)for(int k=0;k<8;k++)q[i*56+k]=last[k][i];
     }
   }
  }
}
}
"""
def parallel(code):
    vector=code.split('FN X step')[0]
    vector=vector.replace('using R=float;', 'using R=float __attribute__((vector_size(32))); inline R V(float x){return R{x,x,x,x,x,x,x,x};}')
    vector=vector.replace('R(', 'V(').replace('if(r>1)r=1;', 'r=(r>V(1.))?V(1.):r;')
    vector=vector.replace('1.e4f,4.f)', '1.e4f,V(4.f))').replace('ab(f),2.f)', 'ab(f),V(2.f))')
    return VECTOR.replace('namespace batch {','namespace batch {\n'+vector)
def signature():return [co.sha(__file__),*active.sign()]
@lru_cache(None)
def kernel(kind):
    p.CPP=w.BASE;fit.legacy.ph.init(kind)
    code=p.CPP.split('FN X record')[0].replace('using R=double;','using R=float;')
    code=code.replace('#ifdef __CUDACC__\n return add(x,b,dt);','#if 1\n return add(x,b,dt);')+STREAM
    assert '#if 1\n return add(x,b,dt);'in code
    vector='avx2'in Path('/proc/cpuinfo').read_text()
    if vector:code+=parallel(code)
    path=D/'tmp'/('sequence_'+hashlib.sha256(code.encode()).hexdigest()[:14]+'.so')
    if not path.exists():
        src=path.with_suffix('.cpp');src.write_text(code)
        out=path.with_suffix('.part')
        sp.run(['g++',*(['-mavx2']if vector else []),'-O3','-std=c++17','-ffp-contract=off','-fPIC','-shared',str(src),'-o',str(out)],check=True)
        out.replace(path)
    dll=ct.CDLL(str(path))
    dll.forward.argtypes=[ct.c_int]*4+[ct.c_void_p]*3+[ct.c_float]+[ct.c_void_p]*2
    dll.forward.restype=None
    dll.sensitivity.argtypes=[ct.c_int]+[ct.c_void_p]*4;dll.sensitivity.restype=None
    dll.accelerated=vector
    if vector:
        dll.accelerate.argtypes=dll.forward.argtypes;dll.accelerate.restype=None
    return dll
def ptr(*arrays):
    for a in arrays:
        assert a.dtype==np.float32 and a.flags.c_contiguous
        yield a.ctypes.data
def valid(value,shape):
    a=np.ascontiguousarray(value,dtype='f')
    if a.shape!=shape or not np.isfinite(a).all():raise ValueError((a.shape,shape))
    return a
def calibration(commands,rx):
    u=valid(commands,(48,));s=valid(rx,(48,3))
    # Same reference layout as the benchmark. Only one trajectory is supplied.
    repeat=lambda x:np.repeat(x[None],512,axis=0)
    out=bank.calibrate(repeat(u),repeat(s))
    return {k:v[:1].copy()for k,v in out.items()}
class Stream:
    @t.inference_mode()
    def __init__(self,model,commands,rx,locks,fit48=None,vector=True):
        self.model=model.eval()
        assert next(self.model.parameters()).device.type=='cpu'
        u=valid(commands,(48,));obs=valid(rx,(48,3))
        self.cal=calibration(u,obs)if fit48 is None else fit48
        self.locks=locks
        z=self.cal
        self.dll=kernel(('base','bend')[int(z['family'][0])])
        self.forward=self.dll.accelerate if vector and self.dll.accelerated else self.dll.forward
        self.params=valid(np.column_stack([z['par'][0],z['mass'][0]]),(7,10))
        self.nominal=self.params[self.params[:,9].argmax()]
        self.j=valid(z['j'],(1,8))
        self.state=self.model.initial(t.from_numpy(valid(z['context'],(1,10))))
        self.physical=np.zeros((8,7,8),'f')
        self.tape=np.zeros((4,8),'f')
        self.cost=np.zeros((1,8),'f')
        self.mass=A.legacy.posterior(self.cost)
        self.info=np.zeros((1,8,9))
        self.prev=0.
        self.pending=None
        self._worlds(u[None],True,True)
        self.dll.sensitivity(1,*ptr(self.nominal,self.tape,u),None)
        self.buffer=u[-5:].copy()
        self.commands=list(u);self.packets=list(obs)
    def _worlds(self,u,write=False,anchor=False):
        u=np.ascontiguousarray(u,dtype='f')
        n,k=u.shape
        assert (n==1 or not write)and n>0 and k>0
        h=np.zeros((n,k,8,6),'f')
        self.forward(n,k,int(write),int(anchor),*ptr(self.params,self.j,self.physical),float(self.prev),*ptr(u,h))
        if write:self.prev=float(u[0,-1])
        return h
    @t.inference_mode()
    def predict(self,issued):
        if self.pending is not None:raise RuntimeError('Consume or mask the preceding packet')
        cmd=valid([[issued]],(1,1));h=self._worlds(cmd,True)
        window=np.concatenate([self.buffer,cmd[0]])
        work=np.empty((8,2,3),'f')
        self.dll.sensitivity(0,*ptr(self.nominal,self.tape,window,work))
        derivative=(work[:,1]-work[:,0])*.5
        self.buffer=window[1:]
        u=A.collapse(cmd,h,self.mass[:,None],self.j)
        x=t.from_numpy(u)
        self.state,y,_,confidence,_=self.model.scan(self.state,x)
        self.pending=(cmd,h,derivative,x[:,0],y[:,0])
        self.commands.append(cmd[0,0])
        return y[0,0].numpy()*SCALE,confidence[0,0].sigmoid().numpy()
    @t.inference_mode()
    def consume(self,packet=None):
        if self.pending is None:raise RuntimeError('No unconsumed prediction')
        cmd,h,S,x,y=self.pending
        if packet is not None:
            rx=valid(packet,(3,))
            _,event,w,self.cost,self.info=A.assemble(cmd,rx[None,None],h,self.j,S[None,None],self.cost,self.info)
            self.mass=w[:,-1]
            o=t.from_numpy(event[:,0])
            if isinstance(self.model,tr.net.Control):self.state=(*self.state[:2],o)
            else:
                if self.model.mode=='flat':o[:,12:]=0.
                self.state=self.model.observe(self.state,x,y,o,self.model.signal(o))
            self.packets.append(rx)
        else:self.packets.append(None)
        self.pending=None
    @t.inference_mode()
    def forecast(self,plans):
        if self.pending is not None:raise RuntimeError('Finish packet handling first')
        if len(plans)<2:raise ValueError('Need a baseline and at least one alternative')
        u=valid(plans,(len(plans),10))
        banked=self._worlds(u)
        f=A.collapse(u[None],banked[None],self.mass[:,None,None],self.j)
        y,r=self.model.forecast(self.state,t.from_numpy(f))
        return y[0].numpy()*SCALE,r[0].numpy()
    def act(self,plans):
        width=len(plans)
        if width not in (4,8):raise ValueError('Only four and eight actions have fitted cutoffs')
        y,r=self.forecast(plans)
        cmd=np.asarray(plans,dtype='f')[None]
        if np.max(abs(cmd-cmd[:,:1]))<=1e-7:return 0,y,r
        index,score=C.scores(y[None],r[None],cmd,'learn')
        return int(C.apply(index,score,self.locks[str(width)])[0]),y,r
    def suggest(self,pulses,plans):
        # Reconstruct exactly once from the observed common history. Hypothetical packets do not
        # enter the stream, and all branch decisions are discarded except the proposed first index.
        if self.pending is not None or len(self.commands)!=144 or any(v is None for v in self.packets):
            raise RuntimeError('This registered probe requires the complete 144-packet history')
        vis=dict(commands=np.asarray(self.commands,dtype='f')[None],
                 rx=np.asarray(self.packets,dtype='f')[None],pulses=valid(pulses,(9,16))[None],plans=valid(plans,(8,10))[None])
        feature=bank.build(vis,self.cal)
        control=self.locks['8'];item=control['chosen']
        threshold=dict(locked=item['threshold']if item else np.inf,q90=control['trials'][9]['threshold'])
        front=active.before(self.model,feature,threshold)
        return int(front['locked_joint'][0]),front
