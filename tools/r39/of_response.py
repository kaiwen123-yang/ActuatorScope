"""Conditional motor response law. Labels and scales are constructed only for offline fitting."""
from nr_model import *
from mx_nrgrade import changes
OF_SEEDS=(46101,46102,46103)
NETS=("joint","direct","gru","point","nohistory","noanchor")
OF_TRAIN=TRAIN+("mx_nrgrade.py","of_response.py")
def level(d,t):
    active=d["gain"]>0.
    assert not active[:,[0,10,11]].any()
    y=changes(t).transpose(0,2,1,3)[active].reshape(-1,24)
    return np.quantile(abs(y),.9,0).clip(DRY)
def physical(d):
    return d["values"][...,6:30]-d["values"][:,:1,6:30]
def reshape24(x):return x.reshape(*x.shape[:2],2,12).swapaxes(2,3)
def encode(d,cut):
    a,b=inputs(d,"parts")
    # A common virtual trajectory carries the pre-cut RMS contribution and peak.
    # Restore each branch's response in physical units before combining futures.
    v=d["features"][...,:4]
    base=d["values"][:,:1,None,6:18].clip(1.e-8)
    rms=(v[...,0]+v[...,1]+base**2).clip(0.)**.5-base
    top=v[...,2]+v[...,3]
    delta=np.stack((rms,top),-1)
    ref=reshape24(physical(d));s=cut.reshape(2,12).T
    centre=np.arcsinh(ref/s*4.)
    z=np.arcsinh(delta/s*4.)
    spec=np.concatenate((centre,z.min(2),z.max(2),z.std(2),
        (delta>DRY).mean(2),(delta<-DRY).mean(2),
        np.log1p(abs(v[...,0]).mean(2)/s[:,0]**2)[...,None],
        np.log1p(v[...,1].mean(2).clip(0.)/s[:,0]**2)[...,None]),-1)
    return (*a,spec.astype("f")),b,centre.astype("f")
def goals(d,t,cut):
    raw=changes(t)
    tags=np.stack((raw< -cut,(raw>= -cut)&(raw< -DRY),abs(raw)<=DRY,(raw>DRY)&(raw<=cut),raw>cut),-1)
    assert (tags.sum(-1)==1).all()
    probs=tags.mean(1).reshape(len(raw),-1,2,12,5).transpose(0,1,3,2,4)
    y=np.arcsinh(4.*raw/cut).reshape(len(raw),3,-1,2,12).transpose(0,2,4,3,1)
    parts,_,flip,_,live=targets(d,t)
    return probs,y,parts,flip,live

class Response(nn.Module):
    def __init__(self,kind):
        super().__init__();self.kind=kind
        self.hist=nn.Sequential(nn.Linear(181,64),nn.SiLU(),nn.Linear(64,24))
        self.state=nn.Sequential(nn.Linear(37+24,64),nn.SiLU(),nn.Linear(64,40))
        self.motion=nn.Sequential(nn.Linear(41+18+33+14,100),nn.SiLU(),nn.Linear(100,56))
        self.local=nn.Sequential(nn.Linear(18,32),nn.SiLU(),nn.Linear(32,20))
        self.rnn=nn.GRU(18,40,batch_first=True)
        self.encoder=nn.Sequential(nn.Linear(136,112),nn.SiLU(),nn.Linear(112,80),nn.SiLU())
        self.repair=nn.Linear(80,5)
        self.predict=nn.Sequential(nn.Linear(80+5+2,80),nn.SiLU(),nn.Linear(80,16))
        self.register_buffer("tau",torch.tensor([.1,.5,.9]))
    def forward(self,c,b,x,q,f,w,spec,a,centre):
        n,r=x.shape[:2];kind=self.kind
        h=self.hist(c if kind!="nohistory"else c*0.)
        st=self.state(torch.cat((b[:,:1],h[:,None,None].expand(-1,1,12,-1)),-1))
        mo=self.motion(torch.cat((x,q[:,:,None].expand(-1,-1,12,-1),f,spec),-1))
        if kind=="gru":
            _,end=self.rnn(w.reshape(-1,11,18))
            bins=end[0].reshape(n,r,12,40)
        else:
            seq=self.local(w);bins=torch.cat((seq.mean(-2),seq.amax(-2)),-1)
        u=self.encoder(torch.cat((st.expand(-1,r,-1,-1),mo,bins),-1))
        fix=self.repair(u)
        z=fix[...,:4]+a
        comp=torch.stack((z[...,0],z[...,1].relu(),z[...,2],z[...,3].relu(),fix[...,4]),-1)
        if kind=="direct":comp=comp*0.
        if kind in ("direct","noanchor"):centre=centre*0.
        code=self.predict(torch.cat((u,comp,centre),-1)).reshape(n,r,12,2,8)
        mid=code[...,6]+centre
        lo=mid-nn.functional.softplus(code[...,5]);hi=mid+nn.functional.softplus(code[...,7])
        return code[...,:5],torch.stack((lo,mid,hi),-1),comp
    def loss(self,c,b,x,q,f,w,spec,a,centre,prob,y,parts,flip,live):
        logits,amount,z=self(c,b,x,q,f,w,spec,a,centre)
        ce=-(logits.log_softmax(-1)*prob).sum(-1)
        error=y[...,None]-amount[...,None,:]
        score=torch.maximum(self.tau*error,(self.tau-1.)*error)
        if self.kind=="point":score=score[...,1:2]
        # Quantile score on all suffixes, with a location loss on the transformed mean.
        reg=score.mean((-1,-2))
        tail=nn.functional.smooth_l1_loss(amount[...,1],y.mean(-1),reduction="none")
        aux=nn.functional.smooth_l1_loss(z[...,:4],parts,reduction="none").mean((-2,-1))
        sw=nn.functional.binary_cross_entropy_with_logits(z[...,4],flip,reduction="none").mean(-1)
        loss=(ce+.85*reg+.12*tail).mean((-1,-2))
        if self.kind!="direct":loss=loss+.17*aux+.06*sw
        wt=live
        return (loss*wt).sum()/wt.sum().clamp_min(1.)
def fit_of(k,s,pilot=False):
    setup(s)
    d=load_data("train",pilot=pilot);t=load_data("train",True,pilot)
    cut=level(d,t)
    x,a,b=encode(d,cut);st=normal(x);st["cut"]=cut
    net=Response(k)
    curve=optimize(net,(*apply_norm(x,st),a,b,*goals(d,t,cut)),30 if pilot else STEPS,10,s)
    return net.cpu().eval(),st,curve
def restore(k,s):
    base=verify(DIR/"offit"/task(k,s))
    net=Response(k);net.load_state_dict(torch.load(base/"net.pt",map_location="cpu",weights_only=True))
    return net.eval(),dict(np.load(base/"stats.npz"))
@torch.no_grad()
def predict_of(d,net,st,cache=None):
    cut=st["cut"]
    x,a,b=encode(d,cut)if cache is None else cache
    raw,amount,fix=net(*tensors((*apply_norm(x,st),a,b),"cpu"))
    flatten=lambda q:q.transpose(2,3).contiguous().flatten(2,3).numpy().astype(float)
    prob=flatten(raw.softmax(-1))
    value=np.sinh(flatten(amount).clip(-12.,12.))*cut[:,None]*.25
    empty=abs(d["moves"]).max((-1,-2))<1.e-10
    if "feedback"in d:empty=empty&(abs(d["feedback"]).max(-1)<1.e-12)
    prob[empty]=np.array([0,0,1,0,0]);value[empty]=0.
    switch=fix[...,4].sigmoid().numpy();switch[empty]=0.
    return dict(prob=prob,amount=value,switch=switch)
def estimate(d,nets):
    cache=encode(d,nets[0][1]["cut"])
    vals=pack([predict_of(d,*a,cache)for a in nets])
    return {k:v.mean(0)for k,v in vals.items()}
