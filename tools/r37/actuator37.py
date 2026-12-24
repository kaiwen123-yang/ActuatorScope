"""Standalone R37 port observer and virtual motor. No controller/device I/O or teacher files.

The 48-sample starting fit can be supplied from a trusted sensor-only calibration.
All calls after that fit operate on CPU. Angles rad, velocity rad/s, time 20 ms,
electrical readings A, predicted transmission torque N m. Synthetic development only.
"""
from __future__ import annotations

import ctypes as ct
import fcntl
import hashlib
from dataclasses import dataclass
from functools import lru_cache
import subprocess
from pathlib import Path
from typing import Callable

import numpy as np
import torch as t
from scipy.stats import qmc

from base37 import D, SCALE, UNIT, get, sha
import motor37
import p1t_stream as base
from p1t_stream import ptr,vector


# All worlds own different states and past commands after a virtual controller step.
# No selected intervention can mutate the observer storage.
SRC=base.CORE+r"""
extern "C" void clocks37(int n,int jobs,const M* models, X* xs,float* delay,
                         const float* commands,float* estimates){
 #pragma omp parallel for num_threads(jobs) if(jobs>1 && n>1)
 for (int i=0;i<8*n;i++){
    M p=models[i%8];float a=delay[2*i],b=delay[2*i+1],u=commands[i];
    X next=advance(p,xs[i],a,b,u,4);
    project(p,next,b,u,estimates+6*i);
    xs[i]=next;delay[2*i]=b;delay[2*i+1]=u;
 }
}
"""


@lru_cache(None)
def clocks():
    file=D/'tmp'/('cpu37_'+hashlib.sha256(SRC.encode()).hexdigest()[:16]+'.so')
    with (D/'tmp'/'cpu37.lock').open('a')as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        if not file.is_file():
            part=file.with_suffix('.part')
            subprocess.run(['g++','-x','c++','-O3','-fopenmp','-ffp-contract=off','-fPIC','-shared',
                            '-std=c++17','-','-o',str(part)],input=SRC,text=True,check=True)
            part.replace(file)
    f=ct.CDLL(str(file)).clocks37
    f.argtypes=[ct.c_int,ct.c_int]+[ct.c_void_p]*5
    f.restype=None
    return f


def load_port(file):
    file=Path(file)
    receipt=get(file.with_suffix('.json'))
    if sha(file)!=receipt['sha']:
        raise ValueError('weight digest mismatch')
    data=t.load(file,map_location='cpu',weights_only=True)
    recipe=data['recipe']
    config=recipe.get('spec',recipe)
    if config.get('mode',config.get('model'))!='port':
        raise ValueError('expected a port world model')
    net=motor37.build('port',config.get('dim',576))
    net.load_state_dict(data['weights'])
    return net.eval()


@dataclass(frozen=True)
class Preview:
    """Shapes are (plan, world, time) and (plan, world, time, six signals)."""
    commands:np.ndarray
    response:np.ndarray
    weights:np.ndarray

    @property
    def mean(self):
        return np.einsum('w,pwts->pts',self.weights,self.response)


class Actuator:
    """One streaming hypothesis bank. Reset via initial history, then predict/consume once per tick."""

    @t.inference_mode()
    def __init__(self,model,commands,packets,calibration=None,threads=1):
        self.net=model.eval()
        if getattr(model,'mode',None)!='port' or next(model.parameters()).device.type!='cpu':
            raise ValueError('CPU port model required')
        self.threads=threads
        u=vector(commands,(48,))
        z=vector(packets,(48,3))
        fit=base.calibration(u,z) if calibration is None else calibration
        par=vector(fit['param'],(1,14))
        context=np.column_stack([2*fit['normalized']-1,np.log1p(fit['residual']),np.log1p(fit['score'])])
        self.state=model.initial(t.from_numpy(vector(context,(1,18))))
        self.weights=model.forecast_weights(self.state)[0].numpy().copy()
        self.evidence=base.Rolling(fit)
        self.models=np.empty((8,14),'f')
        self.states=np.empty((8,8),'f')
        self.delay=np.tile(u[-2:],(8,1)).astype('f')
        self.last=z[-1].copy()
        self.tick=0
        self.buffer=np.empty(10,'f')
        self.measurement=np.empty((8,3),'f')
        self.pending=None
        self.scale=t.from_numpy(SCALE)
        self.advance=clocks()
        self.library=base.library()
        self.library.init(*ptr(par,u,self.models,self.states))
        self.draw=(qmc.Sobol(d=8,scramble=True,seed=63).random_base2(m=16)*2.-1.).astype('f').reshape(256,256,8)

    @t.inference_mode()
    def _step(self,state,xs,delay,u):
        commands=vector(u,(len(xs),8))
        y=np.empty((len(xs),8,6),'f')
        self.advance(len(xs),self.threads,*ptr(self.models,xs,delay,commands,y))
        s,result=self.net.advance_worlds(state,t.from_numpy(commands)/.08,t.from_numpy(y)/self.scale)
        return s,(result*self.scale).numpy()

    @t.inference_mode()
    def predict(self,command:float):
        """Advance on one already issued command. Return readings before assimilating its reply."""
        if self.pending is not None:
            raise RuntimeError('pending packet')
        i=self.tick%8
        if i==0:
            self.initial=self.states.copy()
            self.theta=self.models.copy()
            self.complete=True
            self.buffer[:2]=self.delay[0]
        self.buffer[2+i]=command
        self.state,v=self._step(self.state,self.states[None],self.delay[None],np.full((1,8),command,'f'))
        self.pending=v
        return self.weights@v[0]

    @t.inference_mode()
    def consume(self,packet):
        """Apply that one packet. None means it was absent; never substitute a future message."""
        if self.pending is None:
            raise RuntimeError('predict first')
        i=self.tick%8
        if packet is None:
            self.complete=False
        else:
            self.last=vector(packet,(3,)).copy()
            self.measurement[i]=self.last
            measured=t.from_numpy(self.last[None])/self.scale[:3]
            self.state=self.net.receive(self.state,measured,t.from_numpy(self.pending)/self.scale)
        if i==7 and self.complete:
            replay=np.empty((8,8,3),'f')
            cost=np.empty((8,2),'f')
            fit=np.empty((8,7),'f')
            coords=np.empty((8,8),'f')
            self.library.assimilate(self.threads,*ptr(self.buffer,self.measurement,
                    self.draw[(self.tick//8)%len(self.draw)],self.theta,self.initial,self.models,
                    self.states,replay,cost,fit,coords))
            support=t.from_numpy(self.evidence.update(self.measurement,replay,cost,fit)[None])
            x=t.from_numpy(coords[None]/np.array([.08,3.,.08,3.]*2,'f'))
            self.state=self.net.update(self.state,support,x)
            self.weights=self.net.forecast_weights(self.state)[0].numpy().copy()
        self.pending=None
        self.tick+=1

    @t.inference_mode()
    def _forecast(self,n,h,controller:Callable):
        if self.pending is not None:
            raise RuntimeError('complete the current sample before a preview')
        x=np.repeat(self.states[None],n,axis=0)
        delay=np.repeat(self.delay[None],n,axis=0)
        state=motor37.copies(self.state,n)
        sensor=np.broadcast_to(self.last,(n,8,3)).copy()
        internal=None
        sequence=np.empty((n,8,h),'f')
        output=np.empty((n,8,h,6),'f')
        for j in range(h):
            # A separate call for each world prevents a feedback law from inspecting
            # alternative trajectories or reading a world id.
            if internal is None:
                internal=[None]*8
            for b in range(8):
                action,internal[b]=controller(j,sensor[:,b].copy(),delay[:,b,1].copy(),internal[b])
                sequence[:,b,j]=np.asarray(action,'f')
            if j==0 and not np.array_equal(sequence[:,:,0],np.repeat(sequence[:,:1,0],8,axis=1)):
                raise ValueError('first action must be shared at identical information')
            state,raw=self._step(state,x,delay,sequence[:,:,j])
            output[:,:,j]=raw
            sensor=(np.rint(raw[:,:,:3]/UNIT.astype('f'))*UNIT.astype('f')).astype('f')
        return Preview(sequence,output,self.weights.copy())

    def forecast(self,plans):
        """One or several command sequences in radians, arbitrary horizon."""
        u=np.atleast_2d(np.asarray(plans,'f'))
        if u.ndim!=2 or u.shape[1]==0:
            raise ValueError('nonempty plan matrix required')
        return self._forecast(*u.shape,lambda k,packet,last,state:(u[:,k],None))

    def feedback(self,steps:int,controller:Callable):
        """controller(k, packet[N,3], previous[N], state) -> command[N], next_state.

        Use only the supplied information and known references. Start with state=None.
        The implementation must keep memory in next_state and never in shared globals.
        """
        if steps<1:
            raise ValueError('positive horizon required')
        return self._forecast(1,steps,controller)
