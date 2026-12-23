"""P1T single-instance stream. Optional CUDA fitting once; CPU after calibration.
Maintain an eight-frame filter with finite state. No archive or future measurements are needed.
"""
from functools import lru_cache
from pathlib import Path
import time,ctypes as ct,hashlib,subprocess as sp,os,sys,fcntl,json
import numpy as np,torch as t
import p1t_beam as physics
import p1t_evidence as e
import p1t_net as net
import p1t_predict as forecast
from p1t_beam import M,co,D,d,T
from p1t_data import SCALE
from p1t_predict import tr,C,strict,read,q
CORE=physics.SRC.split('__global__ void filter')[0]
CORE=CORE.replace('#include <cuda_runtime.h>','#include <algorithm>\n#include <cmath>\nusing std::min;using std::max;')
CORE=CORE.replace('#define FN __forceinline__ __device__','#define FN inline')
CODE=CORE+r"""
extern "C" void init(const M* p,const float *u,M *out,X *state){
  X x={};for(int j=0;j<48;j++)x=frame(p[0],x,u,j,4);
  for(int i=0;i<8;i++){state[i]=x;out[i]=p[0];}
}
extern "C" void trajectory(int n,int steps,int commit,int threads,const M *m,X *initial,const float *last,
            const float *plans,float *y){
 #pragma omp parallel for if(n>1 && threads>1) num_threads(threads) schedule(static)
 for(int i=0;i<8*n;i++){
    int b=i/8,g=i%8;
    float a=last[0],prev=last[1];
    M p=m[g];X x=initial[g];
    for(int j=0;j<steps;j++){
      float u=plans[b*steps+j];
      x=advance(p,x,a,prev,u,4);
      project(p,x,prev,u,y+((b*steps+j)*8+g)*6);
      a=prev;prev=u;
    }
    if(commit)initial[g]=x;
 }
}
extern "C" void assimilate(int threads,const float *commands,const float *sensor,const float *design,
        const M *old,const X *start,M *updated,X *state,float *response,float *cost,float *meta,float *coords){
 #pragma omp parallel for if(threads>1) num_threads(threads) schedule(static)
 for(int g=0;g<8;g++){
   float minloss=1.e30f;
   for(int lane=0;lane<(g?32:1);lane++){
     int from=g;if(lane>=17)from=g<=5?0:(g==6?(lane-17)%6:(lane==17?0:6));
     X x=start[from];M p=old[from];float trace[8][3];
     float penalty=revise(p,x,g,lane,design+8*(g*32+lane),old),sum=0.f;
     for(int k=0;k<8;k++){
       x=frame(p,x,commands,k+2,4);sum+=score(x,sensor+3*k);
       trace[k][0]=x.a;trace[k][1]=x.v;trace[k][2]=x.i;
     }
     float value=sum/24.f+penalty;float q[6];
     if(lane==0){
       project(p,x,commands[8],commands[9],q);
       coords[8*g]=x.a;coords[8*g+1]=x.v;coords[8*g+2]=q[3];coords[8*g+3]=x.w;
       cost[2*g]=value;
     }
     if(value<minloss){
       minloss=value;updated[g]=p;state[g]=x;cost[2*g+1]=sum/24.f;
       for(int i=0;i<8;i++)for(int c=0;c<3;c++)response[(i*8+g)*3+c]=trace[i][c];
       float info[7]={p.j,p.f,p.l,p.k,p.b,p.lag,float(lane)};
       for(int k=0;k<7;k++)meta[g*7+k]=info[k];
     }
   }
   X x=state[g];float q[6];project(updated[g],x,commands[8],commands[9],q);
   coords[8*g+4]=x.a;coords[8*g+5]=x.v;coords[8*g+6]=q[3];coords[8*g+7]=x.w;
 }
}
"""
def sign():return [co.sha(__file__),*forecast.sign()]
@lru_cache(None)
def library():
    path=D/'scratch'/('stream_'+hashlib.sha256(CODE.encode()).hexdigest()[:14]+'.so')
    with (D/'state'/'streambuild.lock').open('a')as lk:
        fcntl.flock(lk,fcntl.LOCK_EX)
        if not path.exists():
            cpp=path.with_suffix('.cpp');cpp.write_text(CODE)
            tmp=path.with_suffix('.part')
            sp.run(['g++','-O3','-std=c++17','-fPIC','-shared','-fopenmp','-ffp-contract=off',str(cpp),'-o',str(tmp)],check=True)
            tmp.replace(path)
    lib=ct.CDLL(str(path))
    for name,k,n in [('init',0,4),('trajectory',4,5),('assimilate',1,11)]:
        fn=getattr(lib,name);fn.argtypes=[ct.c_int]*k+[ct.c_void_p]*n;fn.restype=None
    return lib
def ptr(*values):
    for v in values:
        assert v.dtype==np.float32 and v.flags.c_contiguous
        yield v.ctypes.data
def vector(v,shape):
    a=np.ascontiguousarray(v,dtype='f')
    if a.shape!=shape or not np.isfinite(a).all():raise ValueError((shape,a.shape))
    return a
def tensor(v):return t.from_numpy(np.ascontiguousarray(v,dtype='f'))
def calibration(u,observed):
    cmd=vector(u,(48,));y=vector(observed,(48,3))
    copies=lambda x:np.repeat(x[None],512,0)
    start=M.fit.bank.calibrate(copies(cmd),copies(y))
    z=M.refine(start,copies(cmd),copies(y))
    return {k:v[:1].copy()for k,v in z.items()}
class Rolling:
    def __init__(self,cal):
        self.mass=e.PRIOR.astype(float)
        self.info=np.zeros((5,6))
        self.acc=np.zeros(8);self.base=cal['param'][0,[0,4,5,1,2,13]]
    def update(self,rx,alternatives,cost,prop):
        # Follow the same discounted measurement-coordinate equations as p1t_evidence.
        r=((rx-alternatives[:,0])/e.SENSOR).reshape(1,24)
        basis=((alternatives[:,1:6]-alternatives[:,:1])/e.SENSOR).transpose(1,0,2).reshape(5,24)
        self.info=.58*self.info+(basis/np.sqrt(1.+(r/3.)**2))@np.concatenate((basis,r),0).T
        cov=np.linalg.inv(self.info[:,:5]+.8*np.eye(5))
        distinct=np.maximum(0.,1./cov.diagonal()-.8)
        beta=cov@self.info[:,5]
        z=beta*np.sqrt(distinct+.8)
        portion=(distinct/(self.info[:,:5].diagonal()+1.e-9)).clip(0,1)
        permission=distinct/(distinct+2.)*(.25+.75*np.sqrt(portion))
        out=np.zeros((8,4),'f')
        out[1:6]=np.stack((permission,np.log1p(distinct)/6.,np.arcsinh(beta)/2.,np.arcsinh(z)*.33),1)
        out[6:]=out[1:6].max(0)
        a=cost[:,0].astype(float);b=cost[:,1].astype(float)
        diff=-.74*(a-a[0])-.26*(b-b[0])
        self.acc=.58*self.acc+np.tanh(diff)
        logits=4.5*self.acc+np.log(e.PRIOR)
        self.mass=np.exp(logits-logits.max());self.mass/=self.mass.sum()
        pos=(prop[:,:6]-self.base)/[.0085,.11,3.25,80.,.005,5.]
        aux=np.stack((np.log1p(a),np.log1p(b),np.arcsinh(a-b),np.arcsinh(a[0]-a),np.arcsinh(b[0]-b),
             self.acc*4.5/4.,self.mass,prop[:,6]!=0,prop[:,6]>=17),1)
        return np.concatenate((out,pos,aux),1).astype('f')
class Stream:
    """The public interface is predict -> consume -> forecast. Only controls are passed to forecast."""
    @t.inference_mode()
    def __init__(self,model,commands,packets,profile=None,threads=4):
        self.model=model.eval()
        assert next(model.parameters()).device.type=='cpu'and 1<=threads<=8
        self.control=isinstance(model,net.Control)
        self.threads=int(threads)
        x=vector(commands,(48,));y=vector(packets,(48,3))
        c=calibration(x,y)if profile is None else profile
        z=vector(c['param'],(1,14))
        self.profile=c
        self.kernel=library()
        self.context=tensor(np.column_stack((2.*c['normalized']-1.,np.log1p(c['residual']),np.log1p(c['score']))))
        self.pack=np.empty((8,14),'f');self.physical=np.empty((8,8),'f')
        self.kernel.init(*ptr(z,x,self.pack,self.physical))
        self.state=model.initial(self.context)
        self.memory=Rolling(c)
        self.delay=x[-2:].copy()
        self.draw=physics.design().reshape(14,256,8)
        self.n=0;self.samples=0;self.missing=False;self.pending=None
        self.cmd=np.zeros(10,'f');self.receive=np.zeros((8,3),'f')
        self.support=t.zeros((1,8,e.FEATURES))
        self.last=tensor(y[None,-1]/SCALE[:3])
    def _choices(self,u,commit=False):
        k,h=u.shape
        if commit and (h!=1 or k!=1):raise ValueError('One step only')
        output=np.zeros((k,h,8,6),'f')
        self.kernel.trajectory(k,h,int(commit),self.threads,*ptr(self.pack,self.physical,self.delay,u,output))
        if commit:self.delay[:]=[self.delay[-1],u[0,0]]
        row=np.concatenate([u[:,:,None]/.08,(output/SCALE).reshape(k,h,48)],-1)
        return tensor(row)
    @t.inference_mode()
    def predict(self,command):
        if self.pending is not None:raise RuntimeError('Previous packet is pending')
        step=self.n%8
        if step==0:
            self.theta=self.pack.copy();self.saved=self.physical.copy()
            self.cmd[:2]=self.delay
            self.missing=False
        inp=vector([[command]],(1,1));self.cmd[step+2]=command
        x=self._choices(inp,True)
        self.state,prior,_,_=self.model.autonomous(self.state,x)
        self.pending=(x,prior[:,0])
        return prior[0,0].numpy()*SCALE
    @t.inference_mode()
    def consume(self,packet):
        if self.pending is None:raise RuntimeError('No pending prediction')
        x,y=self.pending;pos=self.n%8
        notice=t.zeros((1,4+8*(8+e.FEATURES)))
        if packet is None:
            self.missing=True
        else:
            self.receive[pos]=vector(packet,(3,))
            self.last=tensor(self.receive[pos:pos+1]/SCALE[:3])
            self.samples+=1
            if not self.control:self.state=self.model.observe(self.state,self.last,y)
            notice[:,:3]=self.last;notice[:,3]=1.
        rates=None
        if pos==7 and not self.missing:
            before=self.n//8%14
            tmp=lambda *size:np.empty(size,'f')
            replay=tmp(8,8,3);cost=tmp(8,2);meta=tmp(8,7);taps=tmp(8,8)
            self.kernel.assimilate(self.threads,*ptr(self.cmd,self.receive,self.draw[before],
               self.theta,self.saved,self.pack,self.physical,replay,cost,meta,taps))
            self.support=tensor(self.memory.update(self.receive,replay,cost,meta)[None])
            self.taps=tensor(taps[None]/np.tile(np.array([.08,3.,.08,3.],'f'),2))
            if self.control:
                notice[:,4:]=t.cat([self.support.flatten(1),self.taps.flatten(1)],1)
                self.state=(*self.state[:3],self.support[:,:,16])
            else:
                self.state,rates=self.model.update(self.state,self.support,self.taps)
        if self.control:self.state=(*self.state[:2],notice,self.state[-1])
        self.pending=None;self.n+=1
        return None if rates is None else rates[0].numpy().copy()
    def alternatives(self,plans):
        if self.pending is not None:raise RuntimeError('Consume or mask the current report before deciding')
        return self._choices(vector(plans,(len(plans),10)))[None]
    @t.inference_mode()
    def forecast(self,plans):
        y,r=self.model.forecast(self.state,self.alternatives(plans))
        return y[0].numpy()*SCALE,r[0].numpy()
    def choose(self,plans,limits):
        if len(plans)not in (4,8):raise ValueError('Four- or eight-action calibrated menu required')
        controls=vector(plans,(len(plans),10))[None]
        y,r=self.forecast(plans)
        if np.max(abs(controls-controls[:,:1]))<=1.e-7:return dict(original=0,strict=0,y=y,risk=r)
        rules=limits[str(len(plans))]
        idx,scores=C.scores(y[None],r[None],controls,'learn')
        baseline=C.apply(idx,scores,rules['original'])
        strict_rule=strict.score(y[None],r[None],controls)['joint'][0]
        selected=int(strict_rule.argmax())if strict_rule.max()>rules['strict']['joint']['1']else 0
        return dict(original=int(baseline[0]),strict=selected,y=y,risk=r)
    @t.inference_mode()
    def phase(self,system,plans,cut):
        # Retain one joint state, including the last complete block and the latest valid packet.
        if system.backbone is not self.model:raise ValueError('A different backbone cannot consume this state')
        y,r,(s,w,dense,risk)=system.forecast(self.state,self.alternatives(plans),self.last,self.support,self.context)
        controls=np.asarray(plans,dtype='f')
        valid=abs(controls-controls[:1]).max(1)>1.e-7
        score=np.where(valid,risk[0,:,5].numpy(),-np.inf)
        return dict(y=y[0].numpy()*SCALE,support=s[0].sigmoid().numpy(),trajectory=w[0].numpy()*SCALE[3:],
               dense=dense[0].numpy(),outcome=risk[0].numpy(),choice=int(score.argmax())if score.max()>cut else 0)
