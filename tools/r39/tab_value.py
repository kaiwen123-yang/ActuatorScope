"""Cross-fitted continuation values. Hidden gain indexes appear only as grouping coordinates for supervised differences."""
import numpy as np
import torch
from torch import nn
from tm_program import masks
from mx_trfit import seed
VARIANTS=("joint","uncross","history","prices")
SEEDS=(94131,94132,94133)
FOLDS=4
STEPS=1800
BATCH=40
def design(context,features,k):
    # Horizontal slices are deployment inputs. There is no concatenation across counterfactual branches.
    assert context.shape[-1]==330 and features.shape[-2:]==(5,224)
    assert context.shape[:-1]==features.shape[:-2]
    v=np.broadcast_to(context[...,None,:],(*features.shape[:-1],330))
    one=np.broadcast_to(np.eye(5,dtype="f"),(*features.shape[:-1],5))
    if k=="history":q=np.concatenate([v,features[...,188:],one],-1)
    elif k=="prices":q=np.concatenate([features,one],-1)
    else:q=np.concatenate([v,features,one],-1)
    assert np.isfinite(q).all()
    return q.astype("f",copy=False)
def labels(y):
    # Costs of the selected preparation and full continuation are both compared to untouched lead.
    baseline=y[:,:,0:1,0:1,0:1]
    m=masks(y,baseline)
    prob=np.stack([m[k] for k in ("full","task","high","strict")],-1).astype("f")
    d=baseline-y
    norm=np.r_[.07,.10,.08,.08,.10,.40]
    pos=np.tanh(d[...,:6]/norm)
    ref=np.maximum(.01,baseline[...,6:30])
    burden=np.tanh(d[...,6:30]/(.002*ref+.00004))
    # Terminal, overrun, and all task constraints keep their original signs in the raw trajectory.
    z=np.concatenate((prob,pos,burden),-1).astype("f")
    return z
def value(z):
    # Utility for choosing a rule. Final success still uses every original hard inequality.
    return z[...,0]+.08*z[...,1]-.55*z[...,2]+.04*z[...,5]
def choose(z):
    assert z.shape[-1]==5
    return z.argmax(-1)
def folds(n):
    # Retain both signs and all interventions of a parent within the same fold.
    return np.arange(n)//8%FOLDS
class Value(nn.Module):
    def __init__(self,k,avg,sd):
        super().__init__()
        assert k in VARIANTS
        self.k=k
        self.register_buffer("avg",torch.as_tensor(avg,dtype=torch.float32))
        self.register_buffer("sd",torch.as_tensor(sd,dtype=torch.float32))
        self.net=nn.Sequential(nn.Linear(len(avg),192),nn.SiLU(),nn.Linear(192,128),nn.SiLU(),
                               nn.Linear(128,96),nn.SiLU(),nn.Linear(96,34))
    def forward(self,x):
        score=self.net(((x-self.avg)/self.sd).clamp(-9.,9.))
        return torch.cat([score[...,:4].sigmoid(),score[...,4:].tanh()],-1)
    def objective(self,x,t):
        q=self(x)
        # Brier loss and bounded physical margins, followed by paired supervision.
        pred=(q-t).square()
        classify=pred[...,0].mean()+.45*pred[...,1:4].mean()
        measure=pred[...,4:].mean()
        def residual(d):
            # 1. Same mechanism, same preparation and history spectrum. 2. Same action at a different mechanism.
            return d[...,1:]-d[...,:1]
        z=value(q)-value(t)
        within=residual(z)
        joint=(within[:,1]-within[:,0]).square().mean()
        contrast=within.square().mean()
        total=classify+.38*measure+.44*contrast
        if self.k!="uncross":total=total+.22*joint
        return total,torch.stack((total,classify,measure,contrast,joint)).detach()
def train(d,k,s,hold,out=None,steps=STEPS):
    seed(s)
    x=design(d["context"],d["features"],k);n=len(x)
    t=labels(d["labels"])
    valid=np.arange(n) if hold<0 else np.flatnonzero(folds(n)!=hold)
    test=np.arange(n)if hold<0 else np.flatnonzero(folds(n)==hold)
    assert len(test)and len(valid)
    a=x[valid].reshape(-1,x.shape[-1]);mu=a.mean(0,dtype=float);sd=a.std(0,dtype=float).clip(1.e-6)
    del a
    model=Value(k,mu,sd).cuda()
    X=torch.from_numpy(x).cuda();Y=torch.from_numpy(t).cuda()
    rng=np.random.default_rng([s,95191,hold+1])
    idx=torch.from_numpy(rng.choice(valid,size=(steps,BATCH))).cuda()
    person=torch.empty_like(idx[0])
    opt=torch.optim.AdamW(model.parameters(),lr=.00065,weight_decay=.025,capturable=True,fused=True)
    def update():
        opt.zero_grad(set_to_none=True)
        loss,r=model.objective(X[person],Y[person]);loss.backward()
        norm=nn.utils.clip_grad_norm_(model.parameters(),2.,foreach=True)
        opt.step()
        return torch.cat((r,norm.detach()[None]))
    trace=torch.empty((steps,6),device="cuda")
    stream=torch.cuda.Stream();stream.wait_stream(torch.cuda.current_stream())
    graph=torch.cuda.CUDAGraph()
    with torch.cuda.stream(stream):
        for j in range(steps):
            person.copy_(idx[j])
            if j<6:trace[j].copy_(update());continue
            if j==6:
                with torch.cuda.graph(graph,stream=stream):line=update()
            graph.replay();trace[j].copy_(line)
    torch.cuda.current_stream().wait_stream(stream)
    vec=trace.cpu().numpy()
    assert np.isfinite(vec).all()and {int(v["step"])for v in opt.state.values()}=={steps}
    model.eval()
    with torch.no_grad():
        output=torch.cat([model(X[b:b+128]) for b in range(0,n,128)]).cpu().numpy()
    q=value(output[test])
    # The known zero move on a natural history must have exactly zero utility.
    q[:,:,0,:,0]=0.
    action=choose(q)
    gold=value(t[test])
    actual=np.take_along_axis(gold,action[...,None],-1)[...,0]
    base=gold[...,1]
    assert np.all(np.isfinite(q))
    if out:
        torch.save(model.cpu().state_dict(),out/"value.pt")
        np.savez(out/"choice.npz",score=q,index=test,trace=vec)
    return dict(version=k,seed=s,hold=hold,size=len(valid),cases=len(test),steps=steps,
            parameters=sum(p.numel()for p in model.parameters()),benefit=float((actual-base).mean()),
            natural_gain=float((actual[:,:,0,1]-base[:,:,0,1]).mean()),loss=float(vec[-100:,0].mean()))
def restore(k,state):
    m=Value(k,state["avg"],state["sd"])
    m.load_state_dict(state)
    return m.eval().requires_grad_(False)
@torch.no_grad()
def evaluate(models,context,features):
    V=design(context,features,models[0].k)
    x=torch.from_numpy(V)
    return torch.stack([value(m(x))for m in models]).mean(0).numpy()
