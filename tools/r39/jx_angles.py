"""Estimate actuator/task response direction with an explicit physical tangent or a free readout.
Train only on the response of the actual simulated feedback policy. No test feedback in training.
"""
from mx_jxmatrix import MXF,chunks_x,XS
from dx_duonet import torch,nn,setup
from mx_flow import DIR,verify
import numpy as np

ANG_FILES=MXF+("mx_jxmatrix.py","jx_angles.py",DIR/"jxmatrix/summary/done.json")
ANG_SEEDS=(42401,42402,42403)
ANG_ROLES=("direct","shared","memory")
ANG_GROUPS={"pressure":[0,1],"lateral":[2,3],"pressure_peak":[4],"rms_A":list(range(6,12)),
        "rms_Nm":list(range(12,18)),"peak_A":list(range(18,24)),"peak_Nm":list(range(24,30))}
def read_x(split,name):
    blocks=[]
    for node in chunks_x(split):
        p=verify(DIR/"jxmatrix"/node,False)
        with np.load(p/(name+".npz"))as f:blocks.append(dict(f))
    return {k:np.concatenate([v[k]for v in blocks])for k in blocks[0]}
def norm(x):return np.linalg.norm(x,axis=-1,keepdims=True)
def unit(x):return x/np.maximum(norm(x),1.e-10)
def fitstats(d):
    v=norm(d["slope"])
    return dict(mu=d["context"].mean(0),sig=d["context"].std(0).clip(1.e-6),level=d["level"].mean((0,1)),
      sd=d["level"].std((0,1)).clip(1.e-6),mag=v.mean((0,1)).clip(1.e-9))
def prepare_x(d,s):
    g=d["slope"];u=unit(g)
    c=(d["context"]-s["mu"])/s["sig"]
    q=(d["level"]-s["level"])/s["sd"]
    scale=np.log1p(norm(g)/s["mag"])
    mean=unit(g.mean(axis=1,keepdims=True))
    # Include the three-scenario mean and agreement, separately for every row.
    feat=np.concatenate([u,np.broadcast_to(mean,u.shape),scale,(u*mean).sum(-1,keepdims=True)],-1)
    return tuple(a.clip(-5.,5.).astype("f")for a in (feat,c,q))

class Corrector(nn.Module):
    def __init__(self,key):
        super().__init__();self.key=key
        self.state=nn.Sequential(nn.Linear(184,64),nn.SiLU(),nn.Linear(64,24))
        self.mix=nn.Sequential(nn.Linear(98+30+30+24,128),nn.SiLU(),nn.Linear(128,96),nn.SiLU(),nn.Linear(96,48))
        self.register_buffer("tag",torch.eye(30))
    def forward(self,x,c,y):
        h=self.state(c)
        if self.key=="shared":h=h*0.
        f=torch.cat((x,self.tag.expand(*x.shape[:-1],30),y[:,:,None,:].expand(*x.shape[:-1],30),
                      h[:,None,None,:].expand(*x.shape[:-1],24)),-1)
        g=self.mix(f)
        return g if self.key=="direct"else x[...,:48]+g
def numpy_head(w,inputs,key):
    def fc(name,a):return a@w[name+".weight"].T+w[name+".bias"]
    def act(x):return x/(1.+np.exp(-x.clip(-60.,60.)))
    x,c,y=inputs
    h=fc("state.2",act(fc("state.0",c)))
    if key=="shared":h.fill(0.)
    f=np.concatenate([x,np.broadcast_to(w["tag"],(*x.shape[:-1],30)),np.broadcast_to(y[:,:,None,:],(*x.shape[:-1],30)),
                     np.broadcast_to(h[:,None,None,:],(*x.shape[:-1],24))],-1)
    g=fc("mix.4",act(fc("mix.2",act(fc("mix.0",f)))))
    return g if key=="direct"else x[...,:48]+g
def learn_x(key,seed,steps=768):
    setup(seed)
    x=read_x("fit","permitted");y=read_x("fit","target")
    assert not (y["id"]%4>=2).any()
    stat=fitstats(x);d=prepare_x(x,stat)
    target=unit(y["truth"])
    # A zero true row is inactive. Train to report zero there, without inventing a gradient.
    values=[torch.tensor(a,dtype=torch.float32,device="cuda")for a in (*d,target)]
    ind=torch.as_tensor(np.random.default_rng(seed).integers(len(target),size=(steps,48)),device="cuda")
    network=Corrector(key).cuda()
    opt=torch.optim.AdamW(network.parameters(),lr=.0018,weight_decay=.035,fused=True)
    lr=torch.optim.lr_scheduler.CosineAnnealingLR(opt,steps,eta_min=.0001)
    logs=[]
    for i in ind:
        opt.zero_grad(set_to_none=True)
        estimates=network(*(a[i]for a in values[:3]))
        error=(estimates-values[-1][i,None]).square().sum(-1)
        # Squared chord loss. Leave out the discrete release count.
        loss=(error[:,:,:5].sum(-1)+error[:,:,6:].sum(-1)).mean()/29.
        loss.backward();nn.utils.clip_grad_norm_(network.parameters(),1.);opt.step();lr.step()
        logs.append(loss.detach())
    trace=torch.stack(logs).cpu().numpy()
    assert np.isfinite(trace).all()and trace[:40].mean()>trace[-40:].mean()
    network.cpu().eval()
    w={k:v.numpy()for k,v in network.state_dict().items()}
    small=tuple(z[:9]for z in d)
    with torch.no_grad():a=network(*(torch.from_numpy(v)for v in small)).numpy()
    err=float(abs(a-numpy_head(w,small,key)).max())
    assert err<2.e-5
    return dict(w=w,s=stat,loss=trace,err=err,params=sum(p.numel()for p in network.parameters()))
def ang_id(key,seed):return f"{key}_{seed}"
def read_angle(key):
    group=[]
    for seed in ANG_SEEDS:
        src=verify(DIR/"jxangles"/ang_id(key,seed))
        group.append(tuple(dict(np.load(src/(f+".npz")))for f in ("weights","stats")))
    return group
def corrected(d,w,key):
    return np.stack([numpy_head(model,prepare_x(d,stats),key)for model,stats in w]).astype(float)
