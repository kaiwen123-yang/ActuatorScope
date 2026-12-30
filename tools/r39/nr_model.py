"""Common state, paired waveform response, four physical components and calibrated load risk."""
from mx_nrdata import *
from kv_learn import torch,nn,optimize,stats,standard,tensors
from scipy.stats import t as student
TRAIN=FILES+("mx_nrdata.py","nr_model.py",DIR/"nrdata/summary/done.json")
VARIANTS=("parts","direct","energy","peak","coarse","gru")
STEPS=1480
def task(k,s):return f"{k}_{s}"
def load_data(part,labels=False,pilot=False):
    paths=batches(part)[:3]if pilot else batches(part)
    items=[]
    for k in paths:
        with np.load(verify(DIR/"nrdata"/k,False)/("truth.npz"if labels else"legal.npz"))as a:items.append(dict(a))
    return {k:np.concatenate([r[k]for r in items])for k in items[0]}
def asinh(x,scale):return np.arcsinh(x/scale)
def scale_terms(d):
    # Scale with the virtual baseline, never a score from the future, axis by axis.
    r=np.maximum(d["values"][:,:1,6:18],.004)
    p=np.maximum(d["values"][:,:1,18:30],.004)
    return np.stack([r*r*1.e-4,r*r*1.e-6,p*2.e-4,p*2.e-4],-1)
def inputs(d,k):
    c,b,x,q=signals(d)
    features=d["features"]
    n,r=features.shape[:2]
    s=scale_terms(d)
    f=features[...,:10].copy()
    a=f[...,:4].copy()
    waves=features[...,10:].reshape(n,r,3,12,11,6).copy()
    if k=="coarse":
        a[...,:2]=f[...,4:6]
        a[...,2]=f[...,7]-f[...,6];a[...,3]=0.
        waves.fill(0.)
    u=asinh(a,s[:,:,None])
    a0=u[:,:,0]
    sec=np.stack((f[...,4],f[...,5],f[...,0]-f[...,4],f[...,1]-f[...,5]),-1)
    if k=="coarse":sec[...,2:]=0.
    aux=asinh(sec,s[:,:,None,:,[0,1,0,1]])
    timing=np.concatenate((f[...,8:9]/2200.,f[...,9:10]/2200.,
                  ((abs(f[...,9:10]-f[...,8:9])>=50)*1.)),axis=-1)
    if k=="coarse":timing.fill(0.)
    phys=np.concatenate([u,aux,timing],-1)
    pack0=np.concatenate([phys[:,:,0],phys.mean(2),phys.std(2)],-1)
    scale=np.concatenate([s,s[...,2:4]],-1)
    wave=asinh(waves,scale[:,:,None,:,None]).transpose(0,1,3,4,2,5).reshape(n,r,12,11,18)
    return tuple(v.astype("f")for v in (c,b,x,q,pack0,wave)),a0.astype("f")
def targets(d,t):
    # Preserve operation order: subtract in double precision, then cast for optimization.
    y=t["y"];f=t["exact"]
    q=y[...,16:40]-y[:,:,:1,16:40]
    up=q>DRY;down=q<-DRY
    truth=np.stack([down,~(up|down),up],-1).mean(1)
    parts=asinh(f[...,:4],scale_terms(d)[:,None]).mean(1)
    flip=(f[...,3]>DRY).mean(1)
    mark=joint_contact(y[...,:40],y[:,:,:1,:40])
    extra=np.stack((mark["force"],mark["task"],~up[...,:12].any(-1),~up[...,12:].any(-1),mark["joint"]),-1)
    live=(abs(d["moves"]).max((-1,-2))>1.e-10)
    return parts,truth,flip,extra.mean(1),live.astype(float)
def normal(a):
    m={}
    for i,t in enumerate(a):
        x,y=stats(t);m["m"+str(i)]=x;m["s"+str(i)]=y
    return m
def apply_norm(a,s):
    return tuple(standard(v,s["m"+str(j)],s["s"+str(j)])for j,v in enumerate(a))

class Components(nn.Module):
    def __init__(self,key):
        super().__init__();self.key=key
        self.history=nn.Sequential(nn.Linear(181,64),nn.SiLU(),nn.Linear(64,16))
        self.state=nn.Sequential(nn.Linear(37+16,56),nn.SiLU(),nn.Linear(56,32))
        self.motion=nn.Sequential(nn.Linear(41+18+33,88),nn.SiLU(),nn.Linear(88,48))
        self.temporal=nn.Sequential(nn.Linear(18,24),nn.SiLU(),nn.Linear(24,16))
        self.sequence=nn.GRU(18,32,batch_first=True)
        self.encode=nn.Sequential(nn.Linear(32+48+32,96),nn.SiLU(),nn.Linear(96,64),nn.SiLU())
        self.repair=nn.Linear(64,5)
        self.risk=nn.Sequential(nn.Linear(64+5,48),nn.SiLU(),nn.Linear(48,6))
        self.joint=nn.Sequential(nn.Linear(64+18+16+4,56),nn.SiLU(),nn.Linear(56,5))
        self.register_buffer("weights",torch.tensor([1.,.55,2.5]))
        self.register_buffer("importance",torch.tensor([1.,1.,2.,2.,12.]))
        mask=dict(energy=[1,1,0,0],peak=[0,0,1,1],direct=[0]*4,coarse=[0]*4).get(key,[1]*4)
        self.register_buffer("terms",torch.tensor(mask,dtype=torch.float32))
    def forward(self,c,b,x,q,features,wave,anchor):
        n,r=x.shape[:2]
        past=self.history(c)
        state=self.state(torch.cat((b[:,:1],past[:,None,None,:].expand(-1,1,12,-1)),-1))
        h=self.motion(torch.cat((x,q[:,:,None].expand(-1,-1,12,-1),features),-1))
        if self.key=="gru":
            _,last=self.sequence(wave.reshape(-1,11,18))
            w=last[0].reshape(n,r,12,32)
        else:
            frame=self.temporal(wave)
            w=torch.cat((frame.mean(-2),frame.amax(-2)),-1)
        u=self.encode(torch.cat((state.expand(-1,r,-1,-1),h,w),-1))
        raw=self.repair(u)
        adj=raw[...,:4]+anchor
        corr=torch.stack((adj[...,0],adj[...,1].clamp_min(0.),adj[...,2],adj[...,3].clamp_min(0.)),-1)
        fix=torch.cat((corr,raw[...,4:]),-1)
        score=self.risk(torch.cat((u,fix),-1)).view(n,r,12,2,3).transpose(2,3).reshape(n,r,24,3)
        up=torch.softmax(score,-1)[...,2].reshape(n,r,2,12)
        quality=self.joint(torch.cat((u.mean(2),q,past[:,None].expand(-1,r,-1),up.mean(-1),up.amax(-1)),-1))
        return score,quality,fix
    def loss(self,c,b,x,q,f,w,anchor,parts,truth,flip,extra,live):
        score,quality,z=self(c,b,x,q,f,w,anchor)
        code=-torch.log_softmax(score,-1)*truth*self.weights
        ce=code.sum(-1).mean(-1)
        absolute=nn.functional.smooth_l1_loss(z[...,:4],parts,reduction="none")
        aux=(absolute*self.terms).mean((-1,-2))
        peak=nn.functional.binary_cross_entropy_with_logits(z[...,4],flip,reduction="none").mean(-1)
        taskloss=nn.functional.binary_cross_entropy_with_logits(quality,extra,reduction="none")
        # Same number of labeled futures per parent. Raw stimuli stay in training but never in the deployment menu.
        loss=ce+.24*aux+.08*self.terms[3]*peak+.36*(taskloss*(1.+(self.importance-1.)*extra)).mean(-1)
        return (loss*live).sum()/live.sum().clamp_min(1.)
def train(key,seed,pilot=False):
    setup(seed);d=load_data("train",pilot=pilot);t=load_data("train",True,pilot)
    x,anchor=inputs(d,key);s=normal(x)
    net=Components(key)
    log=optimize(net,(*apply_norm(x,s),anchor,*targets(d,t)),30 if pilot else STEPS,10,seed)
    return net.cpu().eval(),s,log
def load_net(key,seed):
    p=verify(DIR/"nrfit"/task(key,seed))
    net=Components(key);net.load_state_dict(torch.load(p/"state.pt",map_location="cpu",weights_only=True))
    return net.eval(),dict(np.load(p/"stats.npz"))
@torch.no_grad()
def infer(d,net,s,prepared=None):
    x,anchor=inputs(d,net.key)if prepared is None else prepared
    rows,quality,z=net(*tensors((*apply_norm(x,s),anchor),"cpu"))
    prob=torch.softmax(rows,-1).numpy();hit=torch.sigmoid(quality).numpy()
    out=z.numpy();decoded=np.sinh(out[...,:4].astype(float).clip(-16,16))*scale_terms(d)
    # Equal reference signals give the identity action, including duplicated slots.
    zero=abs(d["moves"]).max((-1,-2))<1.e-10
    decoded[zero]=0.;prob[zero]=np.array([0.,1.,0.])
    return dict(prob=prob,hit=hit,quant=decoded,switch=torch.sigmoid(z[...,4]).numpy())
