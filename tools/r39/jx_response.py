"""Predict action secants from causal hypothesis-conditioned model features.
Learn response rows, never put privileged states or response labels into the inference API.
"""
from mx_jxprobes import chunks,SPLITS,SENS_F,SENS_SEEDS
from jx_transfer import FD_METRICS
from mx_flow import DIR,verify
from dx_duonet import torch,nn,np,setup
import time
JG_FILES=SENS_F+("jx_response.py","mx_jxprobes.py",DIR/"jxprobes/summary/done.json")
HEADS=("direct","row","conditioned")
DEPTH=160

def matrices(split,labels):
    items=[]
    for job in chunks(split):
        p=verify(DIR/"jxprobes"/job,False)
        with np.load(p/("responses.npz"if labels else"permitted.npz"))as d:items.append(dict(d))
    return {k:np.concatenate([v[k]for v in items])for k in items[0]}

def prepare_stats(d,y):
    scales=np.sqrt((y*y).mean((0,1))).clip(1.e-5)
    mean=d["context"].mean(0)
    std=d["context"].std(0)
    old=np.mean(d["level"],(0,1));std0=np.std(d["level"],(0,1))
    return dict(s=scales,mean=mean,sd=np.where(std>1.e-7,std,1.),level=old,std=np.where(std0>1.e-7,std0,1.))

def transform_data(d,stats):
    g=d["slope"]/stats["s"][:,None]
    c=((d["context"]-stats["mean"])/stats["sd"]).clip(-5.,5.)
    y=((d["level"]-stats["level"])/stats["std"]).clip(-5.,5.)
    return tuple(m.astype("f")for m in (g,c,y))
class ResponseHead(nn.Module):
    def __init__(self,name):
        super().__init__();self.name=name
        self.context=nn.Sequential(nn.Linear(184,96),nn.SiLU(),nn.Linear(96,48))
        self.encoder=nn.Sequential(nn.Linear(48+30+30+48,DEPTH),nn.SiLU(),nn.Linear(DEPTH,128),nn.SiLU(),nn.Linear(128,48))
        self.register_buffer("index",torch.eye(30))
        self.register_buffer("weight",torch.tensor([1.5,1.5,1.,1.,1.,0.]+[1.]*24))
    def forward(self,g,c,y):
        shape=g.shape
        p=self.context(c)if self.name!="row"else self.context(c)*0.
        features=torch.cat([g.clip(-4.,4.),self.index.expand(*shape[:-1],30),
                  y[:,:,None,:].expand(*shape[:-1],30),p[:,None,None,:].expand(shape)],dim=-1)
        v=self.encoder(features)
        return .22*v if self.name=="direct"else g+.22*v
    def loss(self,g,c,y,direction,truth):
        new=self(g,c,y)
        value=new@direction[:,None].transpose(-1,-2)
        error=value-truth.transpose(1,2)[:,None]
        penalty=(torch.sqrt(1.+error.square())-1.).mean(3)
        return (penalty*self.weight).mean()+.002*(new-g).square().sum(-1).mean()
def materialize(w,inputs,name):
    g,c,y=inputs
    def layer(k,a):return a@w[k+".weight"].T+w[k+".bias"]
    def swish(q):return q/(1.+np.exp(-q.clip(-70.,70.)))
    h=layer("context.2",swish(layer("context.0",c)))
    if name=="row":h.fill(0.)
    f=np.concatenate([g.clip(-4.,4.),np.broadcast_to(w["index"],(*g.shape[:-1],30)),
          np.broadcast_to(y[:,:,None,:],(*g.shape[:-1],30)),np.broadcast_to(h[:,None,None,:],g.shape)],-1)
    q=layer("encoder.4",swish(layer("encoder.2",swish(layer("encoder.0",f)))))
    return .22*q if name=="direct"else g+.22*q
def fit_response(name,seed,pilot=False):
    setup(seed)
    a=matrices("fit",False);b=matrices("fit",True)
    assert not np.any(b["id"]%4>=2)
    y=b["delta"];stats=prepare_stats(a,y)
    x=transform_data(a,stats)
    values=[torch.tensor(z,device="cuda",dtype=torch.float32)for z in (*x,a["v"],y/stats["s"])]
    model=ResponseHead(name).cuda()
    steps=24 if pilot else 1536
    optimizer=torch.optim.AdamW(model.parameters(),lr=.0017,weight_decay=.002,fused=True)
    scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,steps,eta_min=.0001)
    draw=np.random.default_rng(seed).integers(len(y),size=(steps,48))
    indices=torch.tensor(draw,device="cuda")
    trace=[]
    for ix in indices:
        optimizer.zero_grad(set_to_none=True)
        loss=model.loss(*(q[ix]for q in values));loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(),1.)
        optimizer.step();scheduler.step();trace.append(loss.detach())
    trace=torch.stack(trace).cpu().numpy()
    assert np.isfinite(trace).all()and np.std(trace)>0.
    model.cpu().eval()
    weights={k:q.detach().numpy()for k,q in model.state_dict().items()}
    examples=tuple(v[:12]for v in x)
    with torch.no_grad():torch_result=model(*(torch.tensor(v)for v in examples)).numpy()
    gap=float(abs(torch_result-materialize(weights,examples,name)).max())
    assert gap<1.e-4
    return stats,weights,trace,gap,sum(p.numel()for p in model.parameters())
