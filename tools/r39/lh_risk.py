"""Infer risk of a positive motor increment from a common state and paired action response.
Only the training and calibration routines can open executed trajectories.
"""
from mx_lhscore import *
from mx_lhpool import chunks
from kv_live import DRY
from lh_space import MENU
RISK_FILES=XFILES+("mx_lhscore.py","lh_risk.py",DIR/"lhscore/summary/done.json")
KINDS=("base","relative","aware")
def legal(part):
    return {k:np.concatenate([np.load(verify(DIR/"lhpool"/j,False)/"legal.npz")[k]for j in chunks(part)])
            for k in ("trace","gain","values","obs","hidden","hyp","prior","past","moves")}
def observed(part):
    return np.concatenate([np.load(verify(DIR/"lhpool"/j,False)/"truth.npz")["y"]for j in chunks(part)])
def packet(d):
    return frame(d["obs"],d["hidden"],np.asarray(d["hyp"]),np.roll(d["past"],-1,-1),d["prior"],d["trace"])
def signed_log(x,s):return np.sign(x)*np.log1p(abs(x)/s)
def signals(d):
    x=d["trace"].astype(float);n,r=x.shape[:2]
    j=np.r_[3:15];mean=x[...,j]
    rms=x[...,18:30];peaks=x[...,31:43]
    ref=x[:,:1]
    ms=mean-mean[:,:1];rs=rms-rms[:,:1];ps=peaks-peaks[:,:1]
    # Local magnitude, energy contribution, temporal credit and competition among peaks.
    v=d["values"];p=np.roll(d["past"],-1,-1)[:,:12]
    prior=d["prior"][:,2:14]
    # v already includes estimated pre-cut peaks and mean squares.
    full=v[:,:,6:18]
    top=v[:,:,18:30]
    scale=np.maximum(full[:,:1],.002)
    mag=np.maximum(top[:,:1],.002)
    dpeak=peaks[:,:1].max(2)
    top2=np.sort(peaks[:,:1],axis=2)[:,:,-2]
    e=2*rms[:,:1]*rs+rs**2
    de=e.sum(2)
    l1=abs(e).sum(2).clip(1.e-12)
    env=np.maximum(abs(ps).max(2),1.e-10)
    peak_at=peaks[:,:1].argmax(2)
    at=np.take_along_axis(ps,peak_at[:,:,None,:],axis=2)[:,:,0]
    damper=(top-top[:,:1])/env
    shared=[np.log(scale),np.log(mag),top2/dpeak.clip(.0001),peak_at/44.,
            p[:,None,:]/mag,np.sqrt(prior[:,None,:])/scale,mean[:,:1].mean(2)/scale]
    effect=[signed_log((full-full[:,:1])/scale,1.e-6),signed_log((top-top[:,:1])/mag,1.e-6),
            signed_log(l1/scale**2,1.e-6),de/l1,damper.clip(-4,4),at/env,
            signed_log(env/mag,1.e-6),signed_log(abs(ms).max(2)/scale,1.e-6),
            signed_log(abs(rs).max(2)/scale,1.e-6)]
    # No actual trace, scene ID or scoring values appear in these features.
    for low,high in ((5,10),(10,16),(16,22),(22,27),(27,32),(32,36),(36,40),(40,44)):
        sl=slice(low,high)
        effect.extend([e[:,:,sl].sum(2)/l1,ps[:,:,sl].max(2)/env,ps[:,:,sl].min(2)/env,
                       signed_log(ms[:,:,sl].mean(2)/scale,1.e-5)])
        shared.append(peaks[:,:1,sl].max(2)/mag)
    broadcast=lambda t:np.broadcast_to(t,(n,r,12))
    flat=lambda a:np.stack([broadcast(t)for t in a],-1)
    context=np.concatenate((d["obs"],d["hidden"],np.eye(3)[d["hyp"].astype(int)]),-1)
    tags=np.broadcast_to(np.eye(12),(n,r,12,12))
    joint=np.tile(d["obs"][:,6:].reshape(n,1,6,10),(1,r,2,1))
    mags=np.concatenate((np.max(abs(d["moves"]),2),np.mean(abs(d["moves"]),2)),axis=-1)
    policy=np.concatenate((signed_log(mags,1.e-5),signed_log(v[:,:,:5]-v[:,:1,:5],1.e-5),d["gain"][...,None]*100.),-1)
    return tuple(q.astype("f")for q in (context,np.concatenate([flat(shared),joint,tags],-1),flat(effect),policy))
def make_std(a):
    x={}
    for j,q in enumerate(a):
        x[f"mu{j}"],x[f"sd{j}"]=stats(q)
    return x
def normalize(a,s):
    return [standard(v,s[f"mu{j}"],s[f"sd{j}"])for j,v in enumerate(a)]
def target(y):
    changes=y[:,:,16:]-y[:,:1,16:]
    up=changes>DRY;down=changes<-DRY
    cls=1.+up.astype(float)-down.astype(float)
    good=joint_contact(y,y[:,:1])
    return cls,np.stack([good["force"],good["task"],~up[:,:,:12].any(-1),~up[:,:,12:].any(-1),good["joint"]],-1).astype(float)
class Rise(nn.Module):
    def __init__(self,k):
        super().__init__();self.k=k
        self.register_buffer("prior",torch.tensor([0.,0.,2.,2.,10.]))
        self.context=nn.Sequential(nn.Linear(181,48),nn.SiLU(),nn.Linear(48,16))
        self.bg=nn.Sequential(nn.Linear(37+16,48),nn.SiLU(),nn.Linear(48,24))
        self.trans=nn.Sequential(nn.Linear(41+18,72),nn.SiLU(),nn.Linear(72,48))
        self.rows=nn.Sequential(nn.Linear(24+48,64),nn.SiLU(),nn.Linear(64,6))
        self.accept=nn.Sequential(nn.Linear(18+16+24+48+4,64),nn.SiLU(),nn.Linear(64,5))
    def forward(self,c,b,x,p):
        n,r=x.shape[:2]
        z=self.context(c)
        if self.k=="relative":z=z*0.
        state=self.bg(torch.cat((b[:,:1],z[:,None,None].expand(-1,1,12,-1)),-1))
        policy=p[:,:,None].expand(-1,-1,12,-1)
        v=self.trans(torch.cat((x,policy),-1))
        if self.k=="base":v=v*0.
        q=self.rows(torch.cat((state.expand(-1,r,-1,-1),v),-1)).reshape(n,r,12,2,3).transpose(2,3).reshape(n,r,24,3)
        u=torch.softmax(q,-1)[...,2].reshape(n,r,2,12)
        h=self.accept(torch.cat((p,z[:,None].expand(-1,r,-1),state.mean(2).expand(-1,r,-1),v.mean(2),
                            u.mean(-1),u.amax(-1)),-1))
        return q,h
    def loss(self,c,b,x,p,cls,label,valid):
        rows,net=self(c,b,x,p)
        v=cls.long()
        pick=-torch.gather(torch.log_softmax(rows,-1),-1,v[...,None])[...,0]
        weight=torch.where(v==2,2.9,1.)
        # Class-balanced auxiliary supervision must not reweight the independent test or its denominator.
        sign=(pick*weight).mean(-1)
        hit=nn.functional.binary_cross_entropy_with_logits(net,label,reduction="none")
        hit=hit*(1.+label*self.prior)
        return ((sign+.40*hit.mean(-1))*valid).sum()/valid.sum().clamp_min(1.)
def train(k,s,steps):
    setup(s);d=legal("fit");y=observed("fit")
    x=signals(d);spec=make_std(x);truth,qual=target(y)
    net=Rise(k)
    log=optimize(net,(*normalize(x,spec),truth,qual,(d["gain"]>0.).astype("f")),steps,20,s)
    return net.cpu().eval(),spec,log
def load_rise(k,s):
    p=verify(DIR/"lhrisk"/task(k,s))
    net=Rise(k);net.load_state_dict(torch.load(p/"state.pt",map_location="cpu",weights_only=True))
    return net.eval(),dict(np.load(p/"stats.npz"))
@torch.no_grad()
def risk(a,net,s):
    v,t=net(*tensors(normalize(a,s),"cpu"))
    return torch.softmax(v,-1).numpy(),torch.sigmoid(t).numpy()
