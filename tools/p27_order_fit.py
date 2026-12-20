"""One recognizer per model/seed, shared across four matched pulse orders."""
import argparse,itertools,json
from pathlib import Path
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
import p27_recognize as rec
from p27_order import packets,data,NAMES,TAG
from p19_bench import digest,store_json

MODES=["plain","events","responses","independent","paired"]
SCORE=MODES+["shift_events"]
STEPS=768
CODE=digest(Path(__file__))
TASKS=[(m,s) for s in rec.SEEDS for m in MODES]


def templates():
    # Unit-sign commands around zero. The internal reference generator is odd
    # in relative command, and the two activation flags are unchanged by sign.
    d,f,v,a=np.array(list(itertools.product(*rec.LEVELS))).T
    d=d.astype(int)
    rows=[]
    for y in packets():
        x=np.zeros(108);r=x.copy();speed=x.copy()
        oldv=olda=np.zeros(108,dtype=bool)
        steps=[]
        for j in range(240):
            r+=f*(y[np.maximum(0,j-d)]-r)
            request=1000.*(r-x)
            dv=np.clip(request,-v,v)-speed
            fv=np.abs(request)>v
            fa=np.abs(dv)>.001*a
            speed+=np.clip(dv,-.001*a,.001*a)
            x+=.001*speed
            steps.append(np.stack([(r-y[j])/.02,(x-y[j])/.03,speed/10.,np.abs(speed)/10.,
                        fv,fa,fv&fa,oldv&~fv,olda&~fa],-1))
            oldv,olda=fv,fa
        rows.append(np.stack(steps).reshape(30,8,108,9).mean(1))
    q=np.stack(rows)
    q=q-q.mean(2,keepdims=True)
    assert q.shape==(4,30,108,9) and np.isfinite(q).all()
    return torch.from_numpy(q.astype("f"))


def inputs(v):
    x=torch.from_numpy(v["x"][:,1:]).clone()
    x[:,:,7]=0.
    y=x[:,:,0,:]*.3
    y=y-y[:,:,:1]
    expected=torch.tensor(np.stack(packets()),dtype=torch.float32)[None]
    sign=torch.sign((y*expected).sum(-1))
    assert sign.abs().min()==1.
    torch.testing.assert_close(y*sign[:,:,None],expected.expand_as(y),atol=2.e-7,rtol=2.e-6)
    # Normalize the sign of known command and measured changes. Leave valid bits unchanged.
    x[:,:,:6]*=sign[:,:,None,None]
    x[:,:,0]-=x[:,:,0,:1].clone()
    return x


class Recognizer(nn.Module):
    def __init__(self,mode):
        super().__init__()
        self.mode=mode
        self.local=nn.Sequential(nn.Conv1d(8,24,7,2,3),nn.GroupNorm(4,24),nn.SiLU(),
            nn.Conv1d(24,32,7,2,3),nn.GroupNorm(4,32),nn.SiLU(),
            nn.Conv1d(32,32,7,2,3),nn.GroupNorm(4,32),nn.SiLU())
        self.pos=nn.Parameter(torch.zeros(1,30,32))
        self.context=nn.TransformerEncoderLayer(32,4,64,dropout=0.,activation="gelu",batch_first=True)
        self.global_head=nn.Sequential(nn.Linear(192,64),nn.SiLU(),nn.Linear(64,108))
        self.projection=nn.Linear(32,9)

    def forward(self,x,tpl,shift=False):
        h=self.context(self.local(x).transpose(1,2)+self.pos)
        q=h.transpose(1,2)
        raw=self.global_head(torch.cat([F.adaptive_avg_pool1d(q,3),F.adaptive_max_pool1d(q,3)],2).flatten(1))
        if self.mode!="plain":
            n=4 if self.mode=="responses" else 9
            if shift:
                tpl=torch.cat([tpl[...,:4],tpl[...,4:].roll(7,dims=1)],dim=-1)
            raw=raw+torch.einsum("btl,btkl->bk",self.projection(h)[...,:n],tpl[...,:n])/6.
        return raw.log_softmax(-1).reshape(-1,12,9)


def output(net,mode,x,lookup,i,shift=False):
    if mode in ("independent","paired"):
        a,b=net(x)
        return a.flatten(1)[:,:,None]+b.flatten(1)[:,None,:]
    return net(x,lookup[i],shift)


def make(mode):
    return rec.Paired(mode) if mode in ("independent","paired") else Recognizer(mode)


def cfg(mode,seed):
    return dict(code=CODE,tag=TAG,mode=mode,seed=seed,steps=STEPS)


def fit(d,mode,seed,x,labels,lookup):
    rec.configure(seed)
    f=d/"private"/"order"/f"{mode}_{seed}.pt"
    if f.with_suffix(".json").exists():
        z=json.loads(f.with_suffix(".json").read_text())
        assert z["cfg"]==cfg(mode,seed) and digest(f)==z["sha"]
        return
    net=make(mode)
    opt=torch.optim.AdamW(net.parameters(),lr=.002,weight_decay=.01)
    gen=torch.Generator().manual_seed(7100+seed)
    trace=[]
    for step in range(STEPS):
        j=torch.randint(len(x),(64,),generator=gen)
        i=torch.randint(4,(64,),generator=gen)
        y=output(net,mode,x[j,i],lookup,i)
        obj=F.nll_loss(y.flatten(1),labels[j])
        opt.zero_grad(set_to_none=True);obj.backward()
        nn.utils.clip_grad_norm_(net.parameters(),2.,error_if_nonfinite=True);opt.step()
        if (step+1)%128==0:
            trace.append([step+1,obj.item()])
            print(mode,seed,trace[-1],flush=True)
    torch.save(net.state_dict(),f)
    store_json(f.with_suffix(".json"),dict(cfg=cfg(mode,seed),sha=digest(f),trace=trace,
               params=sum(p.numel() for p in net.parameters())))


@torch.inference_mode()
def evaluate(d,v,x,lookup):
    theta=torch.from_numpy(v["theta"])
    labels=rec.key(theta)
    y=(labels[:,0]*3+labels[:,1])*9+labels[:,2]*3+labels[:,3]
    results=[];log=[]
    for variant in SCORE:
        mode="events" if variant=="shift_events" else variant
        for seed in rec.SEEDS:
            f=d/"private"/"order"/f"{mode}_{seed}.pt"
            r=json.loads(f.with_suffix(".json").read_text())
            assert r["cfg"]==cfg(mode,seed) and digest(f)==r["sha"]
            net=make(mode)
            net.load_state_dict(torch.load(f,map_location="cpu",weights_only=True));net.eval()
            if variant==mode:
                log.append(dict(mode=mode,seed=seed,**{k:r[k] for k in ("trace","sha","params")}))
            per=[]
            for i in range(4):
                z=torch.cat([output(net,mode,u,lookup,torch.full((len(u),),i),variant!=mode)
                             for u in x[:,i].split(64)],0)
                torch.testing.assert_close(z.exp().sum((1,2)),torch.ones(len(z)),atol=1.e-5,rtol=1.e-5)
                probs=(z.logsumexp(2).reshape(-1,4,3),z.logsumexp(1).reshape(-1,3,3))
                err=rec.error(probs,theta)
                per.append(np.column_stack([err,(z.flatten(1).argmax(1)!=y).numpy(),
                    -z.flatten(1)[torch.arange(len(y)),y].numpy()]))
            results.append(np.stack(per))
    a=np.stack(results).reshape(len(SCORE),3,4,len(y),-1)
    path=d/"diagnostic"/"p27_order.npz"
    np.savez_compressed(path,scores=a.astype("f"),flags=v["flags"][:,1:].astype("f"),
                        energy=v["amp"][:,1:],travel=v["travel"][:,1:])
    store_json(path.with_suffix(".json"),dict(code=CODE,design=TAG,sha=digest(path),models=log,
         methods=SCORE,seeds=list(rec.SEEDS),waves=NAMES,hardware=False,
         fields=[*rec.METRICS,"map_wrong","nll_joint"]))
    print("PASS",len(log),"fits, each recognizer is shared over the four permutations",a.shape)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("d",type=Path);p.add_argument("--worker",type=int);p.add_argument("--workers",type=int,default=8)
    a=p.parse_args()
    rec.configure(5101)
    lookup=templates()
    if a.worker is None:
        v=data(a.d,"dev")
        evaluate(a.d,v,inputs(v),lookup)
    else:
        (a.d/"private"/"order").mkdir(exist_ok=True)
        v=data(a.d,"train")
        x=inputs(v)
        labels=rec.key(torch.from_numpy(v["theta"]))
        y=(labels[:,0]*3+labels[:,1])*9+labels[:,2]*3+labels[:,3]
        for mode,s in TASKS[a.worker::a.workers]:fit(a.d,mode,s,x,y,lookup)
