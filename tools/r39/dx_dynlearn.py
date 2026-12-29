"""Conditional low-dimensional drive update. All candidate branches share gamma.
The state-dependent envelope is queried again at every integrator substep.
"""
import torch
from torch import nn
from mx_dxdynamics import *
from dx_fit import setup,tens

DFILES=DEEPFILES+("mx_dxdynamics.py","dx_dynlearn.py","dx_fit.py","dx_belief.py","mx_dxdata.py",
                 DIR/"dxdynamics/summary/done.json")
TYPES=("blind","observed","paired","extra","linear")
SEED_D=(40601,40602,40603)
STEPS_D=1536
SIZE_D=128
S_D=np.repeat([.00018,.008,.005,.007,.009,.008],6)
E_D=np.repeat([.00004,.003,.002,.003,.004,.003],6)

def batch_data(split,small=False,device="cuda"):
    arr=[]
    assert split in ("train","tune")
    for k in chunks(split)[:4]if small else chunks(split):
        with np.load(verify(DIR/"dxdynamics"/k,False)/"samples.npz")as f:arr.append(dict(f))
    return tens({k:np.concatenate([a[k]for a in arr])for k in arr[0]},device)

class EnvelopeNet(nn.Module):
    def __init__(self,kind):
        super().__init__()
        self.kind=kind
        self.register_buffer("s",torch.tensor(S_D,dtype=torch.float32))
        self.register_buffer("d",torch.tensor(E_D,dtype=torch.float32))
        self.register_buffer("mean",torch.zeros(42))
        self.register_buffer("scale",torch.ones(42))
        self.model=nn.Sequential(nn.Linear(42,32),nn.SiLU(),nn.Linear(32,24),nn.SiLU(),nn.Linear(24,4))if kind!="linear"else nn.Sequential(nn.Linear(42,4))
        nn.init.zeros_(self.model[-1].bias)
        nn.init.normal_(self.model[-1].weight,.0,.006)
    def normalize(self,x):
        self.mean.copy_(x.mean((0,1)))
        self.scale.copy_(x.std((0,1)).clamp_min(.05))
    def forward(self,x):
        return 1.45*self.model(((x-self.mean)/self.scale).clamp(-7.,7.)).tanh()
    def loss(self,b,check=False):
        a=self(b["x"])
        deriv=b["raw" if self.kind=="blind"else "adj"]
        e=b["err"]+torch.einsum("btnmof,btf->btnmo",deriv,a)
        n=36 if self.kind=="extra"else 12
        def huber(v,scale):
            q=v[...,:n]/scale[:n]
            return (torch.sqrt(1.+q*q)-1.).mean()
        level=huber(e,self.s)
        delta=e[:,:,1:]-e[:,:,:1]
        diff=huber(delta,self.d)
        joint=huber(delta[1::2]-delta[::2],self.d)
        reg=a.square().mean()
        if check:return torch.stack([level,diff,joint,reg])
        loss=level+.025*reg
        if self.kind!="observed":loss=loss+diff+.50*joint
        return loss

def train_d(kind,seed,out=None,small=False):
    setup(seed)
    clock=time.perf_counter()
    x=batch_data("train",small)
    y=batch_data("tune")if not small else x
    model=EnvelopeNet(kind).cuda()
    model.normalize(x["x"])
    lr=torch.tensor(.003,device="cuda")
    opt=torch.optim.AdamW(model.parameters(),lr=lr,capturable=True,fused=True,weight_decay=.05)
    n=32 if small else STEPS_D
    batches=np.random.default_rng(seed).integers(0,len(x["x"])//2,(n,SIZE_D))
    seq=torch.tensor((batches[:,:,None]*2+np.arange(2)).reshape(n,-1),device="cuda")
    idx=torch.empty_like(seq[0])
    def update():
        opt.zero_grad(set_to_none=True)
        loss=model.loss({k:v[idx]for k,v in x.items()})
        loss.backward()
        norm=nn.utils.clip_grad_norm_(model.parameters(),1.,foreach=True)
        opt.step()
        return torch.stack([loss.detach(),norm.detach()])
    stream=torch.cuda.Stream();stream.wait_stream(torch.cuda.current_stream())
    runs=[];vals=[]
    g=torch.cuda.CUDAGraph()
    with torch.cuda.stream(stream):
        with torch.no_grad():before=model.loss(y,True).tolist()
        for j in range(4):
            idx.copy_(seq[j]);runs.append(update())
        with torch.cuda.graph(g,stream=stream):info=update()
        for j in range(4,n):
            if j==n*3//4:lr.fill_(.0008)
            idx.copy_(seq[j]);g.replay();runs.append(info.clone())
            if (j+1)%384==0 or j+1==n:
                with torch.no_grad():v=model.loss(y,True).tolist()
                vals.append(v)
                print(kind,seed,j+1,np.round(v,5),flush=True)
    torch.cuda.current_stream().wait_stream(stream)
    a=torch.stack(runs).cpu().numpy()
    assert np.isfinite(a).all()and np.std(a[:,0])>0. and np.isfinite(vals).all()
    if out:
        torch.save(model.cpu().state_dict(),out/"net.pt")
        save(out/"curve.npz",history=a)
        result(dict(kind=kind,seed=seed,steps=n,batch=SIZE_D,initial=before,tune=vals,
                    parameters=sum(p.numel()for p in model.parameters()),secs=time.perf_counter()-clock))
    return model

def get_network(kind,seed):
    path=verify(DIR/"dxdynlearn"/f"{kind}_{seed}")
    m=EnvelopeNet(kind)
    m.load_state_dict(torch.load(path/"net.pt",map_location="cpu",weights_only=True))
    return m.eval()
