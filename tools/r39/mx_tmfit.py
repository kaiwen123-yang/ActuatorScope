"""Conditional future value learning. No realized mechanism indicator or unseen response is an input."""
from mx_tmobs import (F,DIR,TOP,GROUPS,MODELS,TASKS,Task,seed,verify,dep,job,blocks,groups,
    load,Path,export,result,torch,np,json,os,sys)
from mx_tmfork import get,F as FORK,name
from torch import nn
import hashlib,time
from tm_program import ACT,PREP
KIND=("coupled","direct","undirected","uncross")
SEEDS=(88901,88902,88903);STEPS=4300;BATCH=192
FIELDS=("total","response","interaction","risk","scalar","norm")
def key(k,s):return k+str(s)
def papers(split):
    return tuple(DIR/"tmobs"/job(split,j)/"done.json"for j in range(len(blocks(split))))
def tensors(split):
    return tuple(DIR/"tmfork"/name(r,j)/"done.json"for r,j in groups(split))
BASE=tuple(dict.fromkeys(F+FORK+("mx_tmfork.py","mx_tmfit.py","mx_tmobs.py","tm_program.py",
    TOP/"experiments/r39/tm_price.md",DIR/"tmfork/summary/done.json",DIR/"tmobs/summary/done.json")))
def role(k):return "coupled" if k=="uncross"else k
def prefix(data,k):
    v=data["pre"];assert v.shape[-2:]==(3,98)
    return np.concatenate((v.reshape(len(v),4,-1),data[role(k)+"_first"]),-1)
def targets(s):
    assert s in ("fit","cal")
    y=np.concatenate([get(r,j)for r,j in groups(s)])
    assert y.shape[1:]==(4,2,3,9,57)
    return y[...,:30]-y[:,:,:,:1,:1,:30]
def scaling(d):
    v=np.mean(d**2,axis=(0,2,3,4))**.5
    return np.maximum(v,np.r_[np.full(6,1.e-5),np.full(24,1.e-6)])
def penalty(u):
    positive=np.maximum(u[...,2:],0.)
    return .5*(u[...,0]+u[...,1])+.12*positive.max(-1)+.15*positive.mean(-1)
def prep(x,y):
    mean=x.mean(0);std=x.std(0).clip(1.e-6)
    norm=scaling(y)
    z=y/norm[None,:,None,None,None]
    loss=penalty(z)
    return ((x-mean)/std).clip(-9.,9.),np.arcsinh(z),loss,dict(center=mean,spread=std,scale=norm)
class Response(nn.Module):
    def __init__(self):
        super().__init__()
        self.pre=nn.Sequential(nn.Linear(320,224),nn.SiLU(),nn.Linear(224,144),nn.LayerNorm(144))
        self.space=nn.Sequential(nn.Linear(148,112),nn.SiLU(),nn.Linear(112,96),nn.SiLU())
        self.head=nn.Linear(96,32)
        actions=np.array([[m,q/.0016,u/.18,b/.20]for m in (-1.,1.)for q in PREP for u,b in ACT])
        self.register_buffer("signals",torch.as_tensor(actions,dtype=torch.float32))
    def forward(self,x,task):
        hot=torch.eye(4,device=x.device)[task]
        v=self.pre(torch.cat((x,hot),-1))
        b=torch.cat((v[:,None].expand(-1,54,-1),self.signals[None].expand(len(x),-1,-1)),-1)
        w=self.head(self.space(b)).reshape(-1,2,3,9,32)
        response=w[...,:31]-w[:,:,:1,:1,:31]
        return response[...,:30],response[...,30],w[...,31]
def train(k,seed0,out,steps=STEPS,limit=None):
    seed(seed0);t0=time.monotonic()
    if limit is None:
        x=prefix(load("fit"),k);y=targets("fit")
    else:
        with np.load(verify(DIR/"tmobs"/job("fit",0))/"seen.npz")as d:x=prefix(dict(d),k)[:limit]
        y=np.concatenate([get(r,i)for r,i in groups("fit")[:limit//4]])
        y=y[...,:30]-y[:,:,:,:1,:1,:30]
    a,b,c,metadata=prep(x,y)
    cast=lambda z:torch.as_tensor(z,dtype=torch.float32,device="cuda")
    A=cast(a);Y=cast(b);C=cast(c)
    danger=cast((y[...,6:]>1.e-7).any(-1))
    m=Response().cuda()
    rng=np.random.default_rng(seed0);ids=rng.integers(0,len(x),size=(steps,BATCH))
    jj=torch.as_tensor(ids,device="cuda");idx=torch.empty_like(jj[0])
    task=torch.arange(BATCH,device="cuda")%4
    w=cast(np.r_[.25,.25,np.full(4,.05),np.full(24,.30/24)])
    lr=torch.tensor(.0016,device="cuda")
    opt=torch.optim.AdamW(m.parameters(),lr=lr,weight_decay=.004,capturable=True,fused=True)
    def update():
        opt.zero_grad(set_to_none=True)
        q,g,r=m(A[idx,task],task)
        e=q-Y[idx,task];f=g-C[idx,task]
        val=((.01+e.square()).sqrt()*w).sum(-1).mean()
        risk=nn.functional.binary_cross_entropy_with_logits(r,danger[idx,task])
        scalar=(.015+f.square()).sqrt().mean()
        dx=e[:,1]-e[:,0]
        dy=f[:,1]-f[:,0]
        cross=(((dx-dx[:,:,:1]).abs()*w).sum(-1)+.5*(dy-dy[:,:,:1]).abs()).mean()
        loss=val+.66*scalar+.05*risk+(.27*cross if k!="uncross"else 0.)
        loss.backward();gn=nn.utils.clip_grad_norm_(m.parameters(),2.,foreach=True)
        opt.step()
        return torch.stack((loss,val,cross,risk,scalar,gn)).detach()
    stream=torch.cuda.Stream();stream.wait_stream(torch.cuda.current_stream());graph=torch.cuda.CUDAGraph()
    tr=torch.empty((steps,6),device="cuda")
    with torch.cuda.stream(stream):
        for step in range(steps):
            idx.copy_(jj[step]);lr.fill_(float(.00005+.00155*(1.+np.cos(np.pi*step/steps))*.5))
            if step<6:tr[step].copy_(update());continue
            if step==6:
                with torch.cuda.graph(graph,stream=stream):v=update()
            graph.replay();tr[step].copy_(v)
    torch.cuda.current_stream().wait_stream(stream)
    trace=tr.cpu().numpy()
    assert np.isfinite(trace).all()and {int(v["step"].item())for v in opt.state.values()}=={steps}
    if out:
        np.savez(out/"scales.npz",**metadata);np.savez(out/"loss.npz",record=trace)
        torch.save(m.cpu().state_dict(),out/"response.pt")
    return dict(kind=k,seed=seed0,parents=len(x),steps=steps,batch=BATCH,parameters=sum(p.numel()for p in m.parameters()),
         elapsed=time.monotonic()-t0,order=hashlib.sha256(ids.tobytes()).hexdigest(),**dict(zip(FIELDS,map(float,trace[-100:].mean(0)))))
def paths(k):return [DIR/"tmfit"/key(k,s)for s in SEEDS]
def models(k):
    out=[]
    for p in paths(k):
        root=verify(p);m=Response()
        m.load_state_dict(torch.load(root/"response.pt",map_location="cpu",weights_only=True))
        with np.load(root/"scales.npz")as f:out.append((m.eval(),dict(f)))
    return out
def plan():
    f=BASE+papers("fit")+tensors("fit")
    q={key(k,s):Task("mx_tmfit.py",(k,s),files=f,gpu=3300)for s in SEEDS for k in KIND}
    q["summary"]=Task("mx_tmfit.py",("summary",),tuple(q));return q
if __name__=="__main__":
    out=Path(os.environ["MX_OUT"])
    if sys.argv[1]=="summary":
        rows=[json.loads((dep(key(k,s))/"result.json").read_text())for s in SEEDS for k in KIND]
        assert all(len({q["order"]for q in rows if q["seed"]==s})==1 for s in SEEDS)
        export(out/"runs.csv",rows)
        result(dict(models=len(rows),steps=sum(t["steps"]for t in rows)))
    else:result(train(sys.argv[1],int(sys.argv[2]),out))
