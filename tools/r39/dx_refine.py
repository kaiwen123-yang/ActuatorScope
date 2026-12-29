"""Learn a common pre-fork correction through physical response tangents.

Neural parameters are not directly fitted to privileged true driver coefficients.
Prediction uses fresh nonlinear propagation rather than the local training teacher.
"""
import torch
from torch import nn
import time
from mx_dxteach import groups,SPLIT,TF,ACTIONS,SEL
from dx_evidence import *
from dx_fit import setup,tens
PROFILES=("readings","effects","diagonal","multitask")
SEEDS2=(40211,40212,40213)
UPDATES=2304
PARENTS=144
RF=TF+("mx_dxteach.py","dx_evidence.py","mx_dxevidence.py","dx_fit.py","dx_belief.py",
       "dx_refine.py",DIR/"dxteach/summary/done.json",DIR/"dxevidence/summary/done.json")
SCALE_STATE=np.repeat([.00010,.0035,.0015,.0035,.005,.004],6)
SCALE_EFFECT=np.repeat([.000025,.0016,.0010,.002,.003,.0025],6)
class Update(nn.Module):
    def __init__(self,kind,h=96):
        super().__init__()
        assert kind in PROFILES
        self.kind=kind
        self.encode=nn.Sequential(nn.Linear(277,h*2),nn.SiLU(),nn.Linear(h*2,h),nn.LayerNorm(h))
        self.mix=nn.Linear(h,3*h)
        self.local=nn.Sequential(nn.Linear(2*h,h),nn.SiLU(),nn.Linear(h,8))
        self.mass=nn.Sequential(nn.Linear(2*h,h),nn.SiLU(),nn.Linear(h,1))
        for m in (self.local[-1],self.mass[-1]):
            nn.init.zeros_(m.bias);nn.init.normal_(m.weight,std=.002)
        self.register_buffer("s",torch.tensor(SCALE_STATE,dtype=torch.float32))
        self.register_buffer("u",torch.tensor(SCALE_EFFECT,dtype=torch.float32))

    def forward(self,x):
        g=self.encode(x["features"])
        q,k,v=self.mix(g).chunk(3,-1)
        w=(q@k.transpose(1,2))*(q.shape[2]**-.5)
        pooled=torch.cat((g,w.softmax(-1)@v),-1)
        delta=torch.cat((self.mass(pooled.mean(1)),self.local(pooled).transpose(1,2).flatten(1)),1)
        # The whitened trust region is shared by every future command on this tape.
        signal=.75*delta.tanh()*x["mask"]
        base=x["root"]
        if self.kind=="diagonal":d=(base.square().sum(-1)+1.e-18).sqrt()*signal
        else:d=torch.bmm(base,signal.unsqueeze(-1)).squeeze(-1)
        return (x["z"]+d).clamp(-1.,1.),signal

    def loss(self,b,training=True):
        z,r=self(b)
        change=torch.bmm(b["H"].flatten(1,3),(z-b["z"]).unsqueeze(-1)).reshape_as(b["err"])
        e=change+b["err"]
        n=36 if self.kind=="multitask"else 12
        def penalty(v,scale):
            z=v[...,:n]/scale[:n]
            return (torch.sqrt(1.+z*z)-1.).mean()
        main=penalty(e,self.s)
        reg=r.square().mean()
        v=e[:,1:]-e[:,:1]
        diff=penalty(v,self.u)
        if not training:return torch.stack([main,diff,reg])
        loss=main+.035*reg
        if self.kind!="readings":
            loss=loss+1.2*diff+.55*penalty(v[1::2]-v[::2],self.u)
        return loss

def coordinates(split,parts=None):
    chunks=[]
    for g in (groups(split)if parts is None else parts):
        p=verify(DIR/"dxevidence"/g,False)
        with np.load(p/"coords.npz")as z:chunks.append(dict(z))
    return {k:np.concatenate([v[k]for v in chunks])for k in chunks[0]}

def dataset(split,small=False):
    pieces=groups(split)[:2]if small else groups(split)
    a=tens(coordinates(split,pieces))
    for g in pieces:
        with np.load(verify(DIR/"dxdata"/g,False)/"labels.npz")as y:
            label=y["Y"][:,ACTIONS,1:5][:,:,:,SEL]
            meta=y["meta"]
            if split=="train":assert np.all(meta[1::2,:3]==meta[::2,:3])
        with np.load(verify(DIR/"dxteach"/g,False)/"simulation.npz")as b:
            err=b["pred"]-label
            H=b["H"]
            for k,v in (("err",err),("H",H)):
                a.setdefault(k,[]).append(torch.as_tensor(v,device="cuda",dtype=torch.float32))
    for k in ("err","H"):a[k]=torch.cat(a[k])
    return a

def fit_one(kind,seed,out=None,small=False):
    setup(seed)
    train=dataset("train",small)
    val=dataset("tune",small)if not small else train
    steps=20 if small else UPDATES
    net=Update(kind).cuda()
    lr=torch.tensor(.0013,device="cuda")
    opt=torch.optim.AdamW(net.parameters(),lr=lr,weight_decay=.002,fused=True,capturable=True)
    pairs=np.random.default_rng(seed).integers(0,len(train["z"])//2,size=(steps,PARENTS))
    indices=torch.tensor((2*pairs[:,:,None]+np.arange(2)).reshape(steps,-1),device="cuda")
    index=torch.empty_like(indices[0])
    def update():
        opt.zero_grad(set_to_none=True)
        loss=net.loss({k:v[index]for k,v in train.items()})
        loss.backward()
        g=nn.utils.clip_grad_norm_(net.parameters(),1.,foreach=True)
        opt.step()
        return torch.stack([loss.detach(),g.detach()])
    graph=torch.cuda.CUDAGraph()
    logs=[];tests=[]
    stream=torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    start=time.monotonic()
    with torch.cuda.stream(stream):
        with torch.no_grad():v0=net.loss(val,False).tolist()
        for t in range(5):
            index.copy_(indices[t]);logs.append(update())
        with torch.cuda.graph(graph,stream=stream):stats=update()
        for t in range(5,steps):
            if t==steps*2//3:lr.fill_(.00042)
            if t==steps*9//10:lr.fill_(.00012)
            index.copy_(indices[t]);graph.replay();logs.append(stats.clone())
            if (t+1)%384==0 or t+1==steps:
                with torch.no_grad():test=net.loss(val,False).tolist()
                tests.append(test)
                print(kind,t+1,np.round(test,6),round(time.monotonic()-start,2),flush=True)
    torch.cuda.current_stream().wait_stream(stream)
    traj=torch.stack(logs).cpu().numpy()
    assert np.isfinite(traj).all()and np.isfinite(tests).all()
    assert np.std(traj[:,0])>1e-9
    if out:
        torch.save(net.cpu().state_dict(),out/"observer.pt")
        save(out/"track.npz",data=traj,tune=tests)
        result(dict(kind=kind,steps=steps,seed=seed,parents=PARENTS,start=v0,tune=tests,
                    parameters=sum(p.numel()for p in net.parameters()),seconds=time.monotonic()-start))
    return tests

def load_update(path,kind,device="cpu"):
    m=Update(kind).to(device)
    m.load_state_dict(torch.load(path/"observer.pt",map_location=device,weights_only=True))
    return m.eval()
