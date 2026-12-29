"""Shared causal estimator and counterfactual contact head. No force input or future feedback."""
import torch
from torch import nn
from mx_dxtouch import *
from dx_fit import setup,tens

TOUCHFILES=SURFILES+("mx_dxtouch.py","dx_touchlearn.py","dx_fit.py","dx_belief.py","mx_dxdata.py",
                     DIR/"dxtouch/summary/done.json")
NETS=("raw","gravity","full","observer","raw_pair","observer_pair")
NET_SEEDS=(40701,40702,40703)
WIDTH=96
TRAIN_STEPS=3072
BATCH=128
SX=np.r_[.10,.085,np.array([.005,.006,.007,.003,.009,.003]),
         np.array([.008,.019,.023,.005,.012,.003])]
SF=np.r_[.15,.15,.17,.015,.075,.09,.026,.09,.025,.012,.095,.11,.008,.034,.005]
SE=np.r_[.045,.045,.052,.005,.018,.026,.008,.026,.006,.006,.023,.028,.003,.010,.002]
PRIOR_WEIGHT=np.r_[4.,3.,np.ones(6),np.ones(6)]
FUTURE_WEIGHT=np.r_[3.,3.,3.,np.full(12,.45)]
def inputs_touch(split,short=False,device="cuda",target=True):
    rows=[];tags=[]
    for key in blocks(split)[:2]if short else blocks(split):
        p=verify(DIR/"dxtouch"/key,False)
        with np.load(p/"legal.npz")as x:rows.append(dict(x))
        if target:
            with np.load(p/"targets.npz")as v:tags.append({k:v[k]for k in ("y","post")})
    x={k:np.concatenate([v[k]for v in rows],axis=0)for k in rows[0]}
    labels={k:np.concatenate([v[k]for v in tags],axis=0)for k in tags[0]}if tags else {}
    return tens(x,device),tens(labels,device)

def cat(*a):return torch.cat(a,dim=-1)

class TouchNet(nn.Module):
    def __init__(self,name,width=WIDTH):
        super().__init__()
        self.name=name;self.width=width
        self.raw=name in ("raw","raw_pair")
        self.pair=name in ("observer_pair","raw_pair")
        self.full=name in ("full","observer","observer_pair")
        self.physical=name in ("observer","observer_pair")
        self.input=nn.Sequential(nn.Linear(NREAD+NFILT,width),nn.SiLU())
        self.temporal=nn.GRU(width,width,batch_first=True)
        self.direct=nn.Sequential(nn.Linear(width,width),nn.SiLU(),nn.Linear(width,14))
        self.response=nn.Sequential(nn.Linear(width,width),nn.SiLU(),nn.Linear(width,45))
        for k,v in dict(kt=plant.KT,sx=SX,sf=SF,se=SE,weight=PRIOR_WEIGHT,wf=FUTURE_WEIGHT,
                        sc=PHYS_SCALE[34:40]).items():
            self.register_buffer(k,torch.as_tensor(v,dtype=torch.float32))
        self.register_buffer("cuts",torch.tensor(MOMENTS,dtype=torch.long))

    def forward(self,x,prior,baseline,h=None,tare=None):
        # All quantities are pre-command. Recover Kt times initial i from equal-and-opposite
        # centering terms so the raw model has exactly the starting measured current too.
        if tare is None:tare=prior[:,:1,8:14]-x[:,:1,NREAD+34:NREAD+40]*self.sc
        measured_i=tare/self.kt+x[:,:,12:18]*.5
        velocity=x[:,:,24:30]*.16
        desired=x[:,:,60:61]*2.
        if self.physical:
            anchor=prior[:,:,:14]
        else:
            ff=desired if self.raw else baseline[:,:,3:4]
            anchor=cat(ff,ff,velocity,measured_i*self.kt)
        if not self.full:
            p=x[:,:,:NREAD]
            if self.raw:query=cat(p,torch.zeros_like(x[:,:,NREAD:]))
            else:query=cat(p,baseline[:,:,3:4]/2.,torch.zeros_like(x[:,:,NREAD+1:]))
        else:query=x
        hseq,hn=self.temporal(self.input(query),h)
        estimate=anchor+self.sx*self.direct(hseq)*2.
        forecast=self.response(hseq).view(len(x),x.shape[1],3,15)
        current=cat(estimate[:,:,:1].expand(-1,-1,3),measured_i.abs(),estimate[:,:,8:14].abs())
        base=current+self.sf*forecast[:,:,0]*1.8
        # Per-branch learned answer as an effect on an explicitly shared baseline.
        offsets=forecast[:,:,1:]*self.sf[:,None].T
        y=cat_response(base,offsets)
        return estimate,y,hn,tare

    def loss(self,inputs,targets,validation=False):
        n,p,length=inputs["x"].shape[:3]
        x={k:t.flatten(0,1)for k,t in inputs.items()}
        estimate,forecast,_,_=self(**x)
        def huber(e,scale,w):
            a=e/scale
            return ((torch.sqrt(1.+a*a)-1.)*w).mean()
        actual=targets["y"].flatten(0,1)
        post=targets["post"].flatten(0,1)
        e=estimate-actual
        error=forecast.index_select(1,self.cuts)-post
        delta=error[:,:,1:]-error[:,:,:1]
        level=huber(e,self.sx,self.weight)
        future=huber(error,self.sf,self.wf)
        effect=huber(delta,self.se,self.wf)
        if validation:
            return torch.stack([level,future,effect,e[:,:,0].square().mean().sqrt(),
                      e[:,FOCUS,0].square().mean().sqrt(),delta[:,:,:,1].square().mean().sqrt()])
        loss=level+.32*future
        if self.pair:
            assert p==2
            cross=delta[1::2]-delta[::2]
            loss+=.42*effect+.23*huber(cross,self.se,self.wf)
        return loss

def cat_response(base,offset):
    expanded=base.unsqueeze(2)
    return torch.cat((expanded,expanded+offset),2)

def train_touch(name,seed,out=None,small=False):
    setup(seed);t0=time.perf_counter()
    d,y=inputs_touch("train",short=small)
    dv,yv=inputs_touch("tune")if not small else (d,y)
    net=TouchNet(name).cuda()
    lr=torch.tensor(.002,device="cuda")
    opt=torch.optim.AdamW(net.parameters(),lr=lr,weight_decay=.0004,fused=True,capturable=True)
    steps=24 if small else TRAIN_STEPS
    samples=np.random.default_rng(seed).integers(0,len(d["x"]),(steps,BATCH))
    ids=torch.tensor(samples,device="cuda");batch=torch.empty_like(ids[0])
    def step():
        opt.zero_grad(set_to_none=True)
        loss=net.loss({k:v[batch]for k,v in d.items()},{k:v[batch]for k,v in y.items()})
        loss.backward()
        norm=nn.utils.clip_grad_norm_(net.parameters(),1.,foreach=True)
        opt.step()
        return torch.stack([loss.detach(),norm.detach()])
    g=torch.cuda.CUDAGraph()
    logs=[];scores0=[]
    stream=torch.cuda.Stream();stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for j in range(4):
            batch.copy_(ids[j]);logs.append(step())
        with torch.cuda.graph(g,stream=stream):stats=step()
        for j in range(4,steps):
            if j==steps*2//3:lr.fill_(.00055)
            if j==steps*9//10:lr.fill_(.00016)
            batch.copy_(ids[j]);g.replay();logs.append(stats.clone())
            if (j+1)%512==0 or j+1==steps:
                with torch.no_grad():s=net.loss(dv,yv,True).tolist()
                scores0.append(s)
                print(name,seed,j+1,np.round(s,5),round(time.perf_counter()-t0,1),flush=True)
    torch.cuda.current_stream().wait_stream(stream)
    a=torch.stack(logs).cpu().numpy()
    assert np.isfinite(a).all()and np.isfinite(scores0).all()
    assert np.std(a[:,0])>0.
    if out:
        torch.save(net.cpu().state_dict(),out/"model.pt")
        save(out/"learning.npz",logs=a,tune=scores0)
        result(dict(kind=name,seed=seed,steps=steps,batch=BATCH,params=sum(p.numel()for p in net.parameters()),
                tune=scores0,final=float(a[-128:,0].mean()),seconds=time.perf_counter()-t0))
    return net

def load_touch(name,seed):
    folder=verify(DIR/"dxtouchfit"/f"{name}_{seed}")
    m=TouchNet(name)
    m.load_state_dict(torch.load(folder/"model.pt",map_location="cpu",weights_only=True))
    return m.eval()
