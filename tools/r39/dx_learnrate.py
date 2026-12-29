"""Action-conditioned supervision for a low-dimensional common posterior, no true mode labels.
The model predicts a correction for each shaper family plus a decision among families.
One set of driver coordinates and weights is shared across every possible action.
"""
import torch
from torch import nn
from dx_mixture import *
from dx_fit import setup,tens

LEARN_FILES=MFILES+("dx_learnrate.py","mx_dxmixture.py","dx_fit.py","dx_belief.py","mx_dxdata.py",
                    DIR/"dxmixture/summary/done.json")
KIN=("route","telemetry","paired","privileged")
RSEEDS=(40401,40402,40403)
S_STD=np.repeat([.00014,.006,.003,.006,.009,.007],6)
A_STD=np.repeat([.00004,.0028,.002,.003,.005,.004],6)
STEPS_R=928
PAIR_B=80

def from_rows(split,partial=False,device="cuda",train=True):
    data=[]
    for name in (keys_shape(split)[:2]if partial else keys_shape(split)):
        src=verify(DIR/"dxmixture"/name,False)
        with np.load(src/"input.npz")as f:
            x={k:f[k]for k in ("feat","mask","z","root","objective")}
        if train:
            assert split in ("train","tune")
            with np.load(verify(DIR/"dxshape"/name,False)/"labels.npz")as lab:
                y=lab["Y"][:,POSITIONS,1:5][:,:,:,SEL_Y]
                if split=="train":
                    ids=lab["meta"]
                    assert np.array_equal(ids[::2,:3],ids[1::2,:3])
            with np.load(src/"tangent.npz")as f:
                x["err"]=f["base"]-y[:,None]
                x["jac"]=f["jac"]
        data.append(tens(x,device))
    return {k:torch.cat([v[k]for v in data])for k in data[0]}

class Corrector(nn.Module):
    def __init__(self,kind):
        super().__init__()
        assert kind in KIN
        self.kind=kind
        # axis shared, no device IDs, true actuator parameters or time after the cut
        self.enc=nn.Sequential(nn.Linear(59,40),nn.SiLU(),nn.Linear(40,24),nn.Tanh())
        self.corr=nn.Linear(48,11)
        self.slow=nn.Linear(24,1)
        self.logits=nn.Sequential(nn.Linear(48,16),nn.SiLU(),nn.Linear(16,1))
        for m in (self.corr,self.slow,self.logits[-1]):
            nn.init.zeros_(m.bias)
            nn.init.normal_(m.weight,std=.001)
        self.register_buffer("s",torch.tensor(S_STD,dtype=torch.float32))
        self.register_buffer("a",torch.tensor(A_STD,dtype=torch.float32))
    def forward(self,x):
        b,m,n=x["feat"].shape[:3]
        feat=x["feat"]
        # 33 coefficients, last innovations from both sensors, context and per-axis score.
        err=feat[:,:,:,33:89].reshape(b,m,n,4,14)
        short=err[:,:,:,:,-2:].flatten(3)
        rms=(err.square().mean(-1)+1.e-6).sqrt()
        context=feat[:,:,:,-14:]
        h=self.enc(torch.cat([feat[:,:,:,:33],short,rms,context],-1))
        mean=h.mean(2)
        slow=self.slow(mean)
        residual=self.corr(torch.cat([h,mean[:,:,None].expand_as(h)],-1))
        code=torch.cat([slow,residual.transpose(2,3).flatten(2)],2)
        if self.kind=="route":code=code*0.
        v=.80*code.tanh()*x["mask"]
        estimate=(x["z"]+(x["root"]@v.unsqueeze(-1)).squeeze(-1)).clamp(-1.,1.)
        # Reference inference costs are computed before the action decision and are not labels.
        J=x["objective"][:,-1]
        prior=-((J-J.amin(1,keepdim=True))/11.).clamp(0.,12.)
        g=self.logits(torch.cat([mean,mean.mean(1,keepdim=True).expand_as(mean)],2)).squeeze(-1)
        logits=prior+3.5*torch.tanh(g)
        return estimate,logits,v
    def loss(self,x,validation=False):
        z,score,v=self(x)
        dz=(z-x["z"]).unsqueeze(-1)
        change=(x["jac"].flatten(2,4)@dz).reshape_as(x["err"])
        err=x["err"]+change
        n=36 if self.kind=="privileged"else 12
        def term(e,s):
            a=e[...,:n]/s[:n]
            return ((torch.sqrt(1.+a.square())-1.)).mean((-1,-2,-3))
        diff=err[:,:,1:]-err[:,:,:1]
        abs_loss=term(err,self.s)
        act_loss=term(diff,self.a)
        object_loss=abs_loss if self.kind=="telemetry"else abs_loss+1.15*act_loss
        p=score.softmax(1)
        if validation:
            a=score.argmax(1,keepdim=True)
            return torch.stack([abs_loss.gather(1,a).mean(),act_loss.gather(1,a).mean(),v.square().mean()])
        # Routing teacher is fit through predictive regret only. Cross-law terms compare paired parents.
        expected=(object_loss*(.8*p+.2/3)).sum(1).mean()
        regret=object_loss.detach()
        reg_target=(-3.*regret).softmax(1)
        auxiliary=-(reg_target*score.log_softmax(1)).sum(1).mean()
        total=expected+.05*auxiliary+.055*v.square().mean()
        if self.kind!="telemetry":
            weighted=(p[:,:,None,None,None]*diff).sum(1)
            mix=term(weighted[1::2]-weighted[::2],self.a)
            total=total+.35*mix.mean()
        return total

def train(kind,seed,out=None,test=False):
    start=time.perf_counter()
    setup(seed)
    d=from_rows("train",test)
    val=from_rows("tune",test)if not test else d
    model=Corrector(kind).cuda()
    steps=24 if test else STEPS_R
    lr=torch.tensor(.003,device="cuda")
    opt=torch.optim.AdamW(model.parameters(),lr=lr,weight_decay=.025,capturable=True,fused=True)
    pairs=np.random.default_rng(seed).integers(0,len(d["feat"])//2,size=(steps,PAIR_B))
    batches=torch.tensor((pairs[:,:,None]*2+np.arange(2)).reshape(steps,-1),device="cuda")
    ids=torch.empty_like(batches[0])
    def update():
        opt.zero_grad(set_to_none=True)
        cur=model.loss({k:a[ids]for k,a in d.items()})
        cur.backward()
        norm=torch.nn.utils.clip_grad_norm_(model.parameters(),1.,foreach=True)
        opt.step()
        return torch.stack([cur.detach(),norm.detach()])
    stream=torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    graph=torch.cuda.CUDAGraph()
    logs=[];tests=[]
    with torch.cuda.stream(stream):
        with torch.no_grad():v0=model.loss(val,True).tolist()
        for i in range(4):
            ids.copy_(batches[i]);logs.append(update())
        with torch.cuda.graph(graph,stream=stream):stats=update()
        for i in range(4,steps):
            if i==steps*3//4:lr.fill_(.0006)
            ids.copy_(batches[i]);graph.replay();logs.append(stats.clone())
            if (i+1)%232==0 or i+1==steps:
                with torch.no_grad():v=model.loss(val,True).tolist()
                tests.append(v)
                print(kind,seed,i+1,np.round(v,5),round(time.perf_counter()-start,1),flush=True)
    torch.cuda.current_stream().wait_stream(stream)
    log=torch.stack(logs).cpu().numpy()
    assert np.isfinite(log).all()and np.isfinite(tests).all()and np.std(log[:,0])>0.
    if out:
        torch.save(model.cpu().state_dict(),out/"model.pt")
        save(out/"history.npz",loss=log,tune=tests)
        result(dict(kind=kind,seed=seed,updates=steps,parents=PAIR_B,seconds=time.perf_counter()-start,
                    parameters=sum(p.numel()for p in model.parameters()),initial=v0,tune=tests,
                    memory_MiB=int(torch.cuda.max_memory_allocated()//2**20)))
    return model

def load_model(kind,seed):
    path=verify(DIR/"dxlearnrate"/f"{kind}_{seed}")/"model.pt"
    m=Corrector(kind)
    m.load_state_dict(torch.load(path,map_location="cpu",weights_only=True))
    return m.eval()
