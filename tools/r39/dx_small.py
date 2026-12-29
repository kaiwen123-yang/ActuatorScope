"""Follow-up regularized estimator, motivated by deterioration on tune updates.

A joint-shared local map and a pooled mass coordinate. All 6*8 drive entries see
the same weights. The held-out check split is never used for model selection.
"""
from dx_refine import *

LOW=("shared","weak")
LOWSEED=(40221,40222,40223)
LOWFILE=RF+("dx_small.py",)
TICKS=480
class LocalUpdate(Update):
    def __init__(self,kind):
        nn.Module.__init__(self)
        assert kind in LOW
        self.kind=kind
        self.local=nn.Sequential(nn.Linear(29,24),nn.SiLU(),nn.Linear(24,16),nn.Tanh(),nn.Linear(16,8))
        self.mass=nn.Sequential(nn.Linear(29,12),nn.Tanh(),nn.Linear(12,1))
        for m in (self.local[-1],self.mass[-1]):
            nn.init.zeros_(m.weight);nn.init.zeros_(m.bias)
        self.register_buffer("s",torch.tensor(SCALE_STATE,dtype=torch.float32))
        self.register_buffer("u",torch.tensor(SCALE_EFFECT,dtype=torch.float32))

    def forward(self,x):
        f=x["features"]
        # Inputs from the causal normal equations, no sensor sequence ID. Last 277-47=230.
        # Local 154:174 are innovations, 174:222 are coefficient features, 222:230 axis/start.
        z=f[:,:,174:182]
        uncertainty=f[:,:,190:198]
        step=f[:,:,214:222]
        mode=f[:,:,230+18:230+22]
        u=torch.cat([z,uncertainty,step,mode,f[:,:,-1:]],-1)
        d=self.local(u)
        a=self.mass(u.mean(1))
        signal=.65*torch.cat([a,d.transpose(1,2).flatten(1)],1).tanh()*x["mask"]
        delta=torch.bmm(x["root"],signal.unsqueeze(-1)).squeeze(-1)
        return (x["z"]+delta).clamp(-1.,1.),signal

    def loss(self,b,training=True):
        if not training:return super().loss(b,False)
        task=super().loss(b,True)
        correction,signal=self(b)
        if self.kind=="weak":
            # suppress change in sharply observed standardized directions
            task=task+.06*signal.square().mean()+.01*(correction-b["z"]).square().mean()
        return task

def fit_small(kind,seed,out):
    setup(seed)
    train=dataset("train");val=dataset("tune")
    net=LocalUpdate(kind).cuda()
    opt=torch.optim.AdamW(net.parameters(),lr=.004,weight_decay=.03,fused=True)
    gen=np.random.default_rng(seed)
    pairs=gen.integers(0,len(train["z"])//2,size=(TICKS,256))
    index=torch.as_tensor((2*pairs[:,:,None]+np.arange(2)).reshape(TICKS,-1),device="cuda")
    rows=[]
    with torch.no_grad():v0=net.loss(val,False).tolist()
    for t in range(TICKS):
        opt.zero_grad(set_to_none=True)
        loss=net.loss({k:v[index[t]]for k,v in train.items()})
        loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(),1.)
        opt.step()
        if (t+1)%80==0:
            with torch.no_grad():test=net.loss(val,False).tolist()
            rows.append(test)
            print(kind,t+1,test,flush=True)
    assert np.isfinite(rows).all()
    torch.save(net.cpu().state_dict(),out/"observer.pt")
    result(dict(kind=kind,seed=seed,steps=TICKS,start=v0,parents=256,tune=rows,parameters=sum(p.numel()for p in net.parameters())))
