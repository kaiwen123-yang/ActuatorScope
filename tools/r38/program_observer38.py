"""A single per-actuator recurrent state and shared low-level program, before choosing an action."""
from pathlib import Path
import numpy as np
import torch as t
from torch import nn
from core38 import SEEDS,sha,read
from program_data38 import U,INITIAL
from base37 import SCALE
import latent_observer38 as prior
import program_mechanics38 as physics
import laws37

METHODS=("drive","fixed","worlds","implicit","nodiff","neural")
PARAMETERS=("position","velocity","electrical","back_emf","pole_ratio","deadband","shape")
CENTRAL=(21.5,.19,735.,12.,.97,.025)
SPAN=(10.,.14,365.,7.,.33,.025)
UNITS=(4.,.07,190.,3.2,.14,.013,1.)


def features(v):
    # First 48 observations describe an unknown device. Commit the fit only after the 48th.
    assert "z" not in v and "classes" not in v and "noise" not in v and "program" not in v
    u,y=v["cmd"].astype("f")/.08,v["packet"].astype("f")/SCALE[:3]
    n,L=u.shape
    assert L>=48 and y.shape==(n,L,3)
    ctx=np.column_stack((2.*v["fit_normalized"]-1.,np.log1p(v["fit_residual"]),np.log1p(v["fit_score"])))
    assert ctx.shape==(n,18)
    x=np.zeros((n,L,30),"f")
    x[:,:,0]=u
    x[:,:,1:4]=y
    x[:,1:,4:8]=x[:,1:,:4]-x[:,:-1,:4]
    x[:,:,8]=u-y[...,0]
    x[:,1:,9]=u[:,:-1]-y[:,1:,0]
    x[:,1:,10]=15.*(x[:,1:,5]-.375*(y[:,1:,1]+y[:,:-1,1]))
    x[:,:,11]=3.*x[:,:,7]
    x[:,47:,12:]=ctx[:,None]
    assert np.isfinite(x).all()
    return np.clip(x,-20.,20.).astype("float16")


class Joint(prior.Observer):
    def __init__(self,method):
        assert method in METHODS
        # All six arms share initialization of the identical input and state-estimation modules.
        super().__init__("belief")
        self.method=method
        self.front[0]=nn.Linear(30,192)
        self.register_buffer("device0",t.tensor(INITIAL,dtype=t.float32))
        self.register_buffer("center0",t.tensor(CENTRAL,dtype=t.float32))
        self.register_buffer("span0",t.tensor(SPAN,dtype=t.float32))
        self.register_buffer("device_units",t.tensor(UNITS,dtype=t.float32))
        self.drive=nn.Sequential(nn.Linear(256,128),nn.SiLU(),nn.Linear(128,7))
        with t.no_grad():
            self.drive[-1].weight.mul_(.2)
            self.drive[-1].bias.zero_()
        if method=="neural":
            self.initial=nn.Linear(256+31+3,160)
            self.advance=nn.GRUCell(4,160)
            self.out=nn.Linear(160,6)
        self.mask=t.ones(30,dtype=t.float32)

    def observe(self,x,packets,supervised=False):
        # The estimator sees each real packet once, no recurrent feedback from a trial plan.
        step=4 if supervised else x.size(1)
        logits,worlds,latent,last=self.read(x,packets,step)
        start=12 if supervised else 0
        logits,worlds,latent=logits[:,start:],worlds[:,start:],latent[:,start:]
        if supervised:
            assert x.size(1)%4==0 and logits.size(1)==(x.size(1)-48)//4
        raw=self.drive(latent).float()
        proposal=self.center0+self.span0*raw[...,:6].tanh()
        evidence=raw[...,6:]
        active=evidence.sigmoid()
        theta=self.device0[...,:6]+active*(proposal-self.device0[...,:6])
        drive=t.cat([theta,active],-1)
        return logits,worlds,latent,drive,evidence[...,0]

    def collapse(self,p,z,h,program,mode="main"):
        if self.method!="worlds" and mode!="all":
            z=(z*p[...,None]).sum(1,keepdim=True)
            p=t.ones_like(p[:,:1])
        if self.method=="fixed" or mode=="original":
            program=self.device0[None].expand_as(program)
        state=t.cat([z,program[:,None].expand(-1,z.size(1),-1)],-1)
        return p,state,h

    def choice(self,x,packets,mode="main"):
        logits,z,h,drive,_=self.observe(x,packets)
        p=logits[:,0].softmax(-1)
        return self.collapse(p,z[:,0],h[:,0],drive[:,0],mode),p,drive[:,0]

    def neural_init(self,p,z,h,y):
        state=(p[...,None]*z).sum(1)
        mech=.1*state[:,:24]/self.units
        program=(state[:,24:]-self.device0)/self.device_units
        return self.initial(t.cat((h,mech,program,y/self.readout[:3]),1)).tanh()

    def given(self,p,z,h,prev,y,plans):
        if self.method=="neural":
            return super().given(p,z,h,prev,y,plans)
        return p,physics.predict(z,prev,plans)

    @t.no_grad()
    def control(self,p,z,h,prev,y,ref,offsets,coeff):
        if self.method!="neural":
            return p,physics.solve(z,prev,offsets,y,ref,coeff)
        n,k,H=offsets.shape
        internal=self.neural_init(p,z,h,y).repeat_interleave(k,0)
        sensor=y[:,None].expand(-1,k,-1)
        prior=sensor
        last=prev[:,None].expand(-1,k)
        memory=t.zeros_like(last)
        seq=[]
        for j in range(H):
            u,memory=laws37.action(sensor,ref[:,j,None],memory,last,coeff[None],offsets[:,:,j])
            internal,v=self.neural_advance(internal,u.flatten(),prior.reshape(-1,3))
            v=v.reshape(n,k,6)
            prior=v[...,:3]
            sensor=(prior/self.resolution).round()*self.resolution
            last=u
            seq.append(t.cat([u[...,None],v],-1))
        return p,t.stack(seq,2)[:,:,None]


def fetch(method,seed,device="cuda"):
    assert method in METHODS and seed in SEEDS
    f=U/"models"/f"{method}_{seed}.pt"
    meta=read(f.with_suffix(".json"))
    assert sha(f)==meta["weights"] and meta["recipe"]["method"]==method and meta["recipe"]["seed"]==seed
    net=Joint(method)
    net.load_state_dict(t.load(f,map_location="cpu",weights_only=True))
    return net.to(device).eval()
