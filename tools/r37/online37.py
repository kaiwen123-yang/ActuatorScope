"""One virtual actuator with B4 updates, optional B6 quadrature and feedback MPC.

Only initial calibration, actually issued commands and returned packets are accepted.
All stepping, estimation and planning after calibration run on CPU. No device I/O.
"""
from copy import deepcopy
from functools import lru_cache
from dataclasses import dataclass
import ctypes as ct
import hashlib
import fcntl
import subprocess
from pathlib import Path
import numpy as np
import torch as t
from torch.nn import functional as F

from base37 import D,SCALE,UNIT,sha,get
import actuator37 as api
from actuator37 import ptr
import query_state37 as query
import moment37
import laws37 as laws
import mpc37 as mpc
import joint37
import interval37
from fresh_predict37 import combine


# Restrict the *existing* full-block physical kernel to the received slots.
# The sum uses /24 exactly as in the GPU trace, even with one observation.
PART=api.base.CODE.split('extern "C" void assimilate')[1]
PART=PART.replace('(int threads,','(int threads,int age,')
PART=PART.replace('k<8;k++','k<age;k++').replace('i<8;i++','i<age;i++')
PART=PART.replace('commands[8],commands[9]','commands[age],commands[age+1]')
HOST=api.base.CORE+'extern "C" void refit'+PART
# Exact same interval quadrature with CPU parallelism over candidates and worlds.
LOOP=interval37.SRC.split('__global__ void envelope37')[1].split('extern "C" int dense37')[0]
LOOP=LOOP.replace('(int n,','(int jobs,int n,')
LOOP=LOOP.replace('int thread=blockIdx.x*blockDim.x+threadIdx.x;',r"""
 #pragma omp parallel for if(jobs>1) num_threads(jobs) schedule(static)
 for(int thread=0;thread<n*a*8*phases;thread++){""")
LOOP=LOOP.replace('if(thread>=n*a*8*phases)return;','')
HOST+='extern "C" void dense'+LOOP+'}\n'


@lru_cache(None)
def kernels():
    f=D/'tmp'/('online_'+hashlib.sha256(HOST.encode()).hexdigest()[:16]+'.so')
    with (D/'tmp'/'online.lock').open('a')as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        if not f.exists():
            temp=f.with_suffix('.part')
            subprocess.run(['g++','-x','c++','-std=c++17','-O3','-ffp-contract=off',
                '-fopenmp','-shared','-fPIC','-','-o',str(temp)],input=HOST,text=True,check=True)
            temp.replace(f)
    lib=ct.CDLL(str(f))
    lib.refit.argtypes=[ct.c_int]*2+[ct.c_void_p]*11
    lib.dense.argtypes=[ct.c_int]*6+[ct.c_void_p]*6
    lib.dense.restype=lib.refit.restype=None
    return lib


def attach(obj,file,parent):
    rec=get(file.with_suffix('.json'))
    assert rec['sha']==sha(file) and rec['recipe']['parent']==parent
    package=t.load(file,map_location='cpu',weights_only=True)
    assert package['recipe']==rec['recipe']
    state=obj.load_state_dict(package['correction'],strict=False)
    assert not state.unexpected_keys and all(k.startswith('port.')for k in state.missing_keys)
    return obj.eval()


def estimators(seed,composed=True):
    base=D/'models'/f'port_{seed}_24_48_576.pt'
    digest=sha(base)
    net=api.load_port(base)
    update=attach(query.Query('full',net),D/'query/models'/f'full_{seed}.pt',digest)
    forecast=(attach(moment37.Moment(net,'moment'),D/'moments/models'/f'moment_{seed}.pt',digest)
              if composed else None)
    return update,forecast


def tensor(x):
    return t.from_numpy(np.ascontiguousarray(x,dtype='f'))


class LastEvidence(api.base.Rolling):
    def update(self,*args):
        self.last=super().update(*args)
        return self.last


class Online:
    """Finite-state observer. Observe once per actual input/packet pair.

    B4 queries require at least one previous complete block plus a current packet.
    Repeating a query does not write the hypothetical refit back to the stream.
    """
    def __init__(self,models,commands,packets,calibration=None,threads=1):
        self.update,self.forecast_net=models
        fit=calibration if calibration is not None else api.base.calibration(
                np.asarray(commands,'f'),np.asarray(packets,'f'))
        self.filter=api.Actuator(self.update.port,commands,packets,fit,threads)
        self.filter.evidence=LastEvidence(fit)
        self.lib=kernels()

    @t.inference_mode()
    def observe(self,issued,returned):
        a=self.filter
        answer=a.predict(float(issued))
        self.age=k=a.tick%8+1
        if k==1:
            self.block=a.tick//8
            self.prior=deepcopy(a.evidence)
        if k==8:
            # Preserve the fast state just before the full physical refit.
            self.old=a.net.receive(a.state,tensor(returned)[None]/a.scale[:3],
                                   tensor(a.pending)/a.scale)
            self.origin=a.states.copy()
        a.consume(returned)
        if k!=8:
            self.old=a.state
            self.origin=a.states.copy()
        return answer

    def partial(self,count):
        a=self.filter
        support=np.zeros((8,8,3),'f')
        cost=np.empty((8,2),'f')
        meta=np.empty((8,7),'f')
        coords=np.empty((8,8),'f')
        x=np.empty_like(a.states)
        m=np.empty_like(a.models)
        scratch=np.zeros_like(a.measurement)
        scratch[:count]=a.measurement[:count]
        self.lib.refit(a.threads,count,*ptr(a.buffer,scratch,a.draw[self.block%len(a.draw)],
                        a.theta,a.initial,m,x,support,cost,meta,coords))
        evidence=deepcopy(self.prior).update(scratch,support,cost,meta)
        return x,m,evidence,coords/np.array([.08,3.,.08,3.]*2,'f')

    def feature(self,n,x,m):
        a=self.filter
        first=self.age-n
        waves=np.empty((n,8,6),'f')
        a.library.trajectory(1,n,0,a.threads,*ptr(m,x,a.buffer[first:first+2],
                             a.buffer[first+2:first+2+n],waves))
        return waves

    @t.inference_mode()
    def snapshot(self):
        a=self.filter
        if a.tick<=8:
            raise ValueError('B4 needs a completed block and one new packet after the initial 48')
        k=self.age
        new_x,new_m,evidence,coords=self.partial(k)
        old=self.old
        plus=a.net.update(old,tensor(evidence)[None],tensor(coords)[None])
        s,h,e,odds,j=(t.stack([old[i],plus[i]],1)for i in (1,2,3,4,5))
        measurements=a.measurement[:k]
        actual=self.feature(k,a.initial,a.theta)
        expected=actual/SCALE
        previous=self.prior.last
        hold=np.zeros(2,'f')
        if k>1:
            hx,hm,support,_=self.partial(k-1)
            prior=self.feature(1,hx,hm)[0]
            for pos,(values,w)in enumerate(((actual[-1],previous),(prior,support))):
                gap=(values[:,:3]-measurements[-1])/np.array([.0015,.045,.035])
                hold[pos]=np.sum(np.log1p(.25*gap**2).mean(-1)*w[:,16])
        sensor=tensor(measurements)/a.scale[:3]
        raw=tensor(expected)
        delta=sensor[:,None]-raw[...,:3]
        residual=F.pad(t.cat((raw,(12.*delta).asinh()),-1).transpose(0,1),(0,0,8-k,0)).flatten(1)
        sequence=t.cat((tensor(a.buffer[2:2+k])[:,None]/.08,sensor),-1)
        record=t.cat((F.pad(sequence,(0,0,8-k,0)).flatten(),t.tensor([k/8.]),tensor(hold).log1p()))
        info=t.cat((residual,tensor(evidence),tensor(coords),tensor(previous),old[-1].expand(8,-1)),-1)
        b=dict(s=s,h=h,e=e,lp=odds.log_softmax(-1),j=j,support=info[None],command=record[None])
        state,mass=self.update.assimilate(b)
        if self.forecast_net is not None:
            state=combine(a.state,state,mass,self.forecast_net)
        return Snapshot(self.forecast_net or self.update.port,state,mass,
                        np.stack([self.origin,new_x]),np.stack([a.theta,new_m]),
                        a.delay.copy(),a.last.copy(),a.threads)

@dataclass(frozen=True)
class Decision:
    command_rad:float
    unmodified_rad:float
    expected_gain_mrad:float
    first_difference:int
    residual:np.ndarray


class Snapshot(joint37.TwoClocks):
    """Immutable query semantics. Each prediction owns its virtual commands and memory."""
    def __init__(self,net,state,mass,xs,models,delay,packet,threads):
        self.net,self.state,self.mass=net,state,mass
        self.xs,self.models=xs,models
        self.delay=tensor(delay.T)[None]
        self.packet=tensor(packet)[None]
        self.threads=threads
        self.scale=tensor(SCALE)

    @property
    def weights(self):
        return self.mass.flatten().numpy().copy()

    def physical(self,x,delay,u):
        raw=np.empty((2,len(u),8,6),'f')
        for arm in range(2):
            commands=np.ascontiguousarray(u[:,arm])
            api.clocks()(len(u),self.threads,*ptr(self.models[arm],x[arm],delay[arm],commands,raw[arm]))
        return raw.transpose(1,0,2,3)

    def copies(self,actions):
        x=np.repeat(self.xs[:,None],actions,1)
        delay=np.repeat(self.delay[0].T.numpy()[None,None],2,0)
        delay=np.ascontiguousarray(np.repeat(delay,actions,1))
        return x,delay

    @t.inference_mode()
    def roll(self,ref,params=None,edits=None,known=None):
        h=len(ref)
        k=len(known) if known is not None else len(params)
        s=query.Query.tile(self.state,k)
        x,delay=self.copies(k)
        seen=self.packet[0].expand(k,2,8,3)
        last=self.delay[0,1].expand(k,2,8)
        memory=t.zeros_like(last)
        values=[]
        for i in range(h):
            if known is None:
                offset=0. if edits is None else edits[:,i,None,None]
                u,memory=laws.action(seen,ref[i],memory,last,params[:,None,None],offset)
            else:
                u=known[:,i,None,None].expand(-1,2,8)
            r=self.physical(x,delay,u.contiguous().numpy())
            s,y=self.net.advance_worlds(s,u.flatten(0,1)/.08,tensor(r).flatten(0,1)/self.scale)
            y=(y*self.scale).view(k,2,8,6)
            seen=laws.quantized(y[...,:3])
            last=u
            values.append(t.cat((u[...,None],y),-1))
        return t.stack(values,3).flatten(1,2)

    def preview(self,target,edits):
        params=mpc.params(edits.shape[1],'cpu')
        return self.roll(target[0],params,edits[0])[None],self.mass.flatten(1)

    def forecast(self,plans):
        known=tensor(np.atleast_2d(plans))
        if known.ndim!=2 or known.shape[1]==0:
            raise ValueError('expected a nonempty matrix of future commands in radians')
        y=self.roll(known[0],known=known)
        return api.Preview(y[...,0].numpy(),y[...,1:].numpy(),self.weights)

    def feedback(self,reference,controllers):
        ref=tensor(reference)
        y=self.roll(ref,params=laws.config(controllers,'cpu'))
        return api.Preview(y[...,0].numpy(),y[...,1:].numpy(),self.weights)

    def burden(self,paths,phases=7):
        k,h=paths.size(1),paths.size(3)
        x,delay=self.copies(k)
        y=paths[0].reshape(k,2,8,h,7).numpy()
        u=np.ascontiguousarray(y[...,0].transpose(0,3,1,2))
        natural=np.stack([self.physical(x,delay,u[:,j])for j in range(h)],1)
        err=y[...,5:7].transpose(0,3,1,2,4)-natural[...,4:6]
        totals=np.zeros((k,4),'f')
        for arm in range(2):
            dst=np.empty((k,8,phases,4),'f')
            # Keep the NumPy storage alive for the entire native call.
            commands=np.ascontiguousarray(u[:,:,arm])
            offsets=np.ascontiguousarray(err[:,:,arm])
            pending=self.delay.numpy()
            kernels().dense(self.threads,1,k,h,phases,4,*ptr(
                self.xs[arm],self.models[arm],pending,commands,offsets,dst))
            totals+=((dst-dst[:1]).max(2)*self.mass[0,arm].numpy()[None,:,None]).sum(1)
        return tensor(totals)[None]

    @t.inference_mode()
    def recommend(self,reference,rule='retain_dense',remaining=None):
        """Return a numerical proposal. The next real observation must cite what was actually sent.

        For a receding residual policy, pass the returned residual at the next step
        only if this proposal was executed. The reference must then be one tick shorter.
        """
        ref=tensor(reference)[None]
        if rule in ('shape','pulse'):
            if ref.shape[1]!=10:
                raise ValueError('shape and pulse use ten planning samples')
            info=mpc.plan(self,ref,rule)
            tail=np.empty(0,'f')
        else:
            work=t.zeros_like(ref) if remaining is None else tensor(remaining).reshape_as(ref)
            info,chosen,_=joint37.plan(self,ref,rule,work)
            tail=chosen[0,1:].numpy().copy()
        u=info[0].numpy()
        return Decision(float(u[0]),float(u[1]),float(u[4]),int(u[3]),tail)
