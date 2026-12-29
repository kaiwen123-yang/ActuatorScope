"""Deployable late action contrast correction with a frozen B; no mechanism identity at inference."""
from dx_duocpu import *
FROZEN_B=("physical","gate_features","gate_linked")
C_LEVEL=("direct","delta","paired")
C_SEEDS=(41201,41202,41203)
C_SIG=np.r_[.045,.045,.045,.052,.045,[.004,.020,.023,.005,.025,.005],[.004,.018,.020,.003,.012,.002]]
C_TARGET=np.r_[3.,1.,1.,1.,.7,np.repeat(.35,12)]
C_MOMENT=np.r_[.22,.22,.25,.52,[.025,.115,.11,.035,.11,.030],[.034,.150,.140,.012,.060,.012]]
C_WIDTH=14+6+34+64+34

def outcome_change(v,request):
    a=v[...,1:,:]
    score=(np.maximum(0.,a[...,1])+.045*np.maximum(0.,a[...,3])+
            .20*np.maximum(0.,a[...,2]-np.maximum(.15,request[...,None])-.12))
    q=np.concatenate([score[...,None],a],axis=-1)
    return q[...,1:,:]-q[...,:1,:]

def encode_branch(state,predicted,signal,tare,action):
    target=2.*action[...,32]
    shape=signal.shape[:-1]
    direct=outcome_change(predicted,target)
    center=np.concatenate((state[...,:1],state[...,:1]*0.,state[...,:1],state[...,:1]*0.,
                           abs(signal),abs(state[...,8:14])),axis=-1)
    relative=(predicted-center[...,None,:])/C_MOMENT
    values=np.concatenate((state[...,:2]/2.,state[...,2:8]/.1,(state[...,8:14]-tare*plant.KT)/.4,
             (signal-tare)/.5,action,relative.reshape(*shape,64),(direct/C_SIG).reshape(*shape,34)),axis=-1)
    assert values.shape[-1]==C_WIDTH
    return values.clip(-10.,10.).astype("f"),direct

def choose_change(delta,guard=False,margin=0.):
    # Rows 1 and 2 stand for -0.35 N and +0.35 N. At a tie keep the unchanged action.
    value=delta[:,0]+margin
    if guard:
        ok=np.all(delta[:,5:]<=1.e-7,axis=1)&(delta[:,3]<=1.e-7)
        value=np.where(ok,value,np.inf)
    return int(np.argmin(np.r_[0.,value]))

class ContrastCPU:
    def __init__(self,kind,w=None):
        assert kind in C_LEVEL
        self.kind=kind;self.w=w
    def read(self,obs,state,branch):
        a,d=encode_branch(state,branch,obs["signal"],obs["tare"],obs["act"])
        if self.kind=="direct":return d
        for layer in ("0","2","4"):
            a=self.w[layer+".weight"]@a+self.w[layer+".bias"]
            if layer!="4":a=swish(a)
        return a.reshape(2,17)*C_SIG
