"""Estimate physical force and the useful feedback signal separately.
Original actuator states, parameter estimates and action predictions are read-only.
"""
from mx_dxoctscore import *
from mx_dxfactordata import *
from dx_duocpu import swish,sigmoid
SPLIT_B_FILES=OE_FILES+FA_FILES+("mx_dxfactordata.py","mx_dxoctscore.py","dx_separate.py",
        DIR/"dxfactordata/summary/done.json",DIR/"dxoctscore/summary/done.json")
BS_SEED=(41701,41702,41703)
BS_HIDDEN=48
BS_STEPS=1792
BS_BATCH=20
BS_TEACH=("plain_pair","feature_pair","coupled_pair","coupled_band",OCT_LIN)
BS_FNS=("state","state_raw","interaction","interaction_raw","track","track_raw","filtered","filtered_raw")
BS_ALWAYS=("local","linear","gru","features","frozen","old_band","blend")
BS_INPUT=6+18+1+6+8+41+7+14+8

def slow_lp(x):
    # The time index is last. Equivalent to a single running recurrence with zero initial bias.
    return x@memory_kernel(x.shape[-1]).astype(x.dtype).T

def arrange_features(x,direction,mechanism,bstate,raw,local,mixed):
    # The final two channels are the only access to the extra ordinary GRU.
    b=bstate[...,0]
    anchor=np.concatenate((x[...,:6],x[...,24:42],x[...,50:51],x[...,54:60],x[...,NREAD:NREAD+8],
                            direction,mechanism,bstate),axis=-1)
    delta=np.stack((local*.5,b*.5,mixed*.5,(b-local)*3.,(mixed-local)*4.,
                    (bstate[...,1]-b)*3.,raw*.5,(raw-b)*3.),axis=-1)
    vec=np.concatenate((anchor,delta),axis=-1)
    assert vec.shape[-1]==BS_INPUT
    return vec.clip(-8.,8.).astype("f")

def branches_b(name):
    path=verify(DIR/"dxfactordata"/name,False)
    with np.load(path/"obs.npz")as f:d=dict(f)
    assert tuple(d)==X_D and np.all(d["x"][...,list(MASKED)]==0.)
    return d

def reader_bs():
    return {k:model_at(k,verify(DIR/"dxoctfit"/name_oct(k,OCT_SEEDS[0])),FactorNet)for k in BS_TEACH[:-1]}

def frozen_features(d,models,linear):
    baseline={};gap=0.
    for k,net in models.items():
        s,t,_,e=emit_batch(net,d,False)
        if k=="coupled_pair":state=s;theta=t
        baseline[k]=s[...,0].copy();gap=max(e,gap)
    u=baseline["plain_pair"]
    local=d["aux"][...,23]
    mean=local+slow_lp(state[...,0]-local)
    vec=arrange_features(d["x"],d["split"],theta,state,u,local,mean)
    ridge=ridge_predict_d(d,OCT_LIN,linear)[0][...,0].astype("f")
    levels=np.stack((local,ridge,u,baseline["feature_pair"],state[...,0],baseline["coupled_band"],
                     .5*(u+state[...,0])),axis=-1)
    return dict(X=vec,base=levels,mixed=mean)

def windows_bs(part,step=4):
    return [part+str(i)for i in range(0,len(fa_parts(part)),step)]

def collect_bs(part,mode="both",limit=None):
    xs=[];ys=[];meta=[]
    if mode!="labels":
        for name in windows_bs(part)[:limit]:
            with np.load(verify(DIR/"dxseparate"/name,False)/"features.npz")as d:xs.append(dict(d))
    if mode!="features":
        stop=limit*4 if limit else None
        for name in fa_parts(part)[:stop]:
            with np.load(verify(DIR/"dxfactordata"/name,False)/"truth.npz")as d:
                ys.append(d["state"][...,0].copy());meta.append(d["meta"])
    x={k:np.concatenate([v[k]for v in xs])for k in xs[0]}if xs else None
    return x,np.concatenate(ys)if ys else None,np.concatenate(meta)if meta else None

def unit_bs(k):
    return k.split("_",1)[0]

class ReadHead(nn.Module):
    def __init__(self,k):
        super().__init__()
        assert k in BS_FNS
        self.k=k;h=BS_HIDDEN
        mask=np.ones(BS_INPUT)
        if not k.endswith("_raw"):mask[-2:]=0.
        self.register_buffer("mask",torch.tensor(mask,dtype=torch.float32))
        self.register_buffer("D",torch.tensor(correction_contrasts(),dtype=torch.float32))
        self.register_buffer("low",torch.tensor(memory_kernel(),dtype=torch.float32))
        self.input=nn.Sequential(nn.Linear(BS_INPUT,h),nn.SiLU())
        self.rnn=nn.GRU(h,h,batch_first=True)
        self.out=nn.Sequential(nn.Linear(h,h),nn.SiLU(),nn.Linear(h,1))
    def forward(self,X):
        shape=X.shape[:-1]
        hidden,_=self.rnn(self.input((X*self.mask).flatten(0,1)))
        return .28*torch.tanh(self.out(hidden)).reshape(shape)
    def loss(self,x,y):
        correction=self(x["X"])
        b=x["base"][...,4];local=x["base"][...,0]
        mode=unit_bs(self.k)
        if mode in ("state","interaction"):
            error=b+correction-y
        elif mode=="track":
            error=x["mixed"]+correction-y
        else:
            target=local+(y-local)@self.low.T
            error=x["mixed"]+correction-target
        def norm(t):return (torch.sqrt(1.+t.square())-1.).mean()
        objective=norm(error/.075)+.025*norm(correction/.06)
        if mode=="interaction":
            contrast=self.D@error[:,:,16:51]
            objective+=.11*norm(contrast[:,:8]/.09)+.16*norm(contrast[:,8:12]/.04)
            objective+=.40*norm(contrast[:,12:14]/.025)+.24*norm(contrast[:,14:]/.018)
        if mode in ("track","filtered"):
            objective+=.15*norm(error[:,:,16:50].mean(-1)/.035)
        return objective

class SingleHead:
    def __init__(self,w):
        self.w=w;self.h=np.zeros(BS_HIDDEN,dtype="f")
    def fc(self,k,v):
        return self.w[k+".weight"]@v+self.w[k+".bias"]
    def step(self,features):
        w=self.w;h=BS_HIDDEN
        a=swish(self.fc("input.0",features*w["mask"]))
        ih=w["rnn.weight_ih_l0"]@a+w["rnn.bias_ih_l0"]
        hh=w["rnn.weight_hh_l0"]@self.h+w["rnn.bias_hh_l0"]
        r=sigmoid(ih[:h]+hh[:h]);z=sigmoid(ih[h:2*h]+hh[h:2*h])
        self.h=z*self.h+(1.-z)*np.tanh(ih[2*h:]+r*hh[2*h:])
        return .28*float(np.tanh(self.fc("out.2",swish(self.fc("out.0",self.h)))[0]))
