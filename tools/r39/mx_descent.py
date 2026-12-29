"""Find joint directions using only predicted costs, never the truth gradients from MX6."""
from mx_feedback import *
import torch.nn.functional as F
from mx_space import DELTAS
from mx_flow import verify_graph
from mx_feedback import SCRIPTS

ROOT_D=3992301
ND=128
GAIN=.18
C_MODELS=("linear","hybrid_original","hybrid_trace","hybrid_pair","gru_pair","attention_pair","residual_pair")
POLICIES=("free","guard","robust","max")
STEPSIZES=(0.,*DELTAS)
EPS=1.e-7

def projected(v,valid):
    # Euclidean projection onto a simplex excluding flat rows.
    a=torch.where(valid,v,-1.e8)
    z=torch.sort(a,descending=True,dim=-1).values
    ix=torch.arange(1,z.shape[-1]+1,device=z.device,dtype=z.dtype)
    level=(z.cumsum(-1)-1.)/ix
    k=((z>level).sum(-1)-1).clamp(min=0)
    return torch.relu(a-level.gather(-1,k[:,None]))

def common(G,rounds=256):
    """Minimum-norm convex combination of normalized sensitivity rows.
    Return the achieved worst first derivative as a certificate, not a solver flag.
    """
    g=G.double().flatten(2)
    length=g.norm(dim=-1)
    ok=length>1.e-6
    ok[:,0]=True  # a zero task gradient must prevent deploying common descent
    g=g/length[...,None].clamp(min=1.e-14)
    gram=g@g.transpose(-1,-2)
    step=1./gram.abs().sum(-1).amax(-1,keepdim=True).clamp(min=1.)
    a=ok.double()/ok.sum(-1,keepdim=True)
    v=a;u=1.
    for j in range(rounds):
        z=projected(v-step*(gram@v[...,None]).squeeze(-1),ok)
        w=(1.+np.sqrt(1.+4.*u*u))*.5
        v=z+(u-1.)/w*(z-a)
        u=w;a=z
    d=-(a[:,None,:]@g).squeeze(1)
    d=d/d.abs().amax(-1,keepdim=True).clamp(min=1.e-14)
    margin=torch.where(ok,-(g@d[...,None]).squeeze(-1),2.).amin(-1)
    return d.float().view(-1,4,6),margin.float()

def price(x,delta,m):
    # Endpoint-only burdens for model ranking; truth scorer measures peaks inside the interval.
    batch=len(delta)
    xt=dict(x,base=x["base"]+delta)
    y,cmd,err=calc(xt,torch.full((batch,),GAIN,device=delta.device),torch.zeros(batch,device=delta.device),m)
    mode=x["task"].long()
    force=(mode==0)|(mode==3)
    ff=y[:,:,25]
    pos=(err.square().sum(-1).mean(1)+1.e-12).sqrt()
    ferr=((ff-x["target"]).square().mean(1)+1.e-12).sqrt()
    main=torch.where(force,ferr,pos)
    g0=x["config"][:,None,6:12]
    kt=torch.as_tensor(plant.KT,device=delta.device,dtype=delta.dtype)
    conditions=torch.cat([y[:,:,6:12]+g0/kt,y[:,:,12:18]+g0],2)
    rms=(conditions.square().mean(1)+1.e-14).sqrt()
    pk=conditions.abs().amax(1)
    return torch.cat([main[:,None],rms,pk,(force*ff.amax(1))[:,None]],1)

def differentiate(x,m):
    u=torch.zeros((len(x["base"]),4,6),device=x["base"].device,requires_grad=True)
    y=price(x,u,m)
    g=torch.stack([torch.autograd.grad(v.sum(),u,retain_graph=(j<25))[0]for j,v in enumerate(y.unbind(1))],1)
    assert torch.isfinite(g).all()
    return g.detach()

def optimize(x,models):
    device=x["base"].device
    grads=torch.stack([differentiate(x,m) for m in models])
    main=grads.mean(0)
    free=-main[:,0]/main[:,0].abs().amax((1,2),keepdim=True).clamp(min=1.e-12)
    descent,margin=common(main)
    # Second direction scales axes by measured drive usage, with a floor to retain low-load authority.
    i=x["past"][:,-1,6:12]*torch.as_tensor(plant.KT,device=device,dtype=torch.float32)+x["config"][:,6:12]
    use=(i.abs()/torch.as_tensor(plant.CAP,device=device,dtype=torch.float32)).clamp(.025,.6)
    scale=(use/use.amax(1,keepdim=True))[:,None,:]
    adjusted,margin2=common(main*scale[:,None])
    adjusted=adjusted*scale
    adjusted=adjusted/adjusted.abs().amax((1,2),keepdim=True).clamp(min=1.e-12)
    a=torch.tensor(DELTAS,device=device,dtype=torch.float32)
    zero=torch.zeros_like(free)
    dirs=torch.stack([free,descent,adjusted],1)
    candidates=(dirs[:,:,None]*a[None,None,:,None,None]).flatten(1,2)
    candidates=torch.cat((zero[:,None],candidates),1)
    n,b=len(x["base"]),candidates.shape[1]
    expanded={k:v.repeat_interleave(b,0)for k,v in x.items()}
    with torch.no_grad():
        pred=torch.stack([price(expanded,candidates.reshape(-1,4,6),m).view(n,b,-1) for m in models],0)
    assert torch.isfinite(pred).all()
    mean=pred.mean(0)
    cert=torch.stack((margin,margin2),1)
    valid=torch.cat([torch.ones((n,1+len(a)),device=device,dtype=torch.bool),
                     (cert>1.e-6).repeat_interleave(len(a),1)],1)
    limits=torch.as_tensor(np.tile(np.r_[plant.IMAX,plant.CAP],2),device=device,dtype=torch.float32)
    maximum=(mean[:,:,1:25]/limits).amax(2)
    ok=(mean[:,:,1:]<=mean[:,:1,1:]+EPS).all(2)
    allok=(pred[:,:,:,1:]<=pred[:,:,:1,1:]+EPS).all((0,3))
    masks=[torch.ones_like(ok),ok,allok,maximum<=maximum[:,:1]+EPS]
    choices=[]
    for mask in masks:
        loss=torch.where(valid&mask,mean[:,:,0],float("inf"))
        choices.append(torch.argmin(loss,dim=1))
    idx=torch.stack(choices,1);rows=torch.arange(n,device=device)[:,None]
    return dict(policy=candidates[rows,idx],choice=idx,margin=cert,base=mean[:,0],
                estimated=mean[rows,idx],ok=ok[rows,idx])

def proposer(name,data,batch=256):
    setup(39087)
    if name=="linear":ms=[None]
    else:
        kind,version=name.split("_")
        ms=[fitted(kind,version,s) for s in SEEDS]
        for m in ms:m.requires_grad_(False)
    n=len(data["task"])
    v={k:torch.as_tensor(x.reshape(n*16,*x.shape[2:]),device="cuda")for k,x in data.items()}
    groups=[]
    for start in range(0,n*16,batch):
        z=optimize({k:x[start:start+batch]for k,x in v.items()},ms)
        groups.append({k:x.detach().cpu().numpy() for k,x in z.items()})
    out={k:np.concatenate([g[k]for g in groups]).reshape(n,16,*x.shape[1:])for k,x in groups[0].items()}
    for i in (0,12):
        # Reuse the identical legal prefix. Do not allow GPU roundoff to change a decision.
        for key in VALKEY:np.testing.assert_array_equal(data[key][:,i],data[key][:,i+1])
        for key in out:out[key][:,i+1]=out[key][:,i]
    return out

def simulate(legal,state,seed,i,proposals,sub):
    measured=[]
    for ix,(task,phase,side) in enumerate(ALL):
        tr=scenario(seed,i,task,side);obj=tr.arm(sub)
        st=state["x"][ix],state["queue"][ix]
        bank={}
        for c in proposals[ix]:
            if c.tobytes() not in bank:
                r=action_roll(tr,obj,SCHEDULE[task][phase],st,legal,ix,GAIN,0.,perturb=c)
                bank[c.tobytes()]=r["all"]
            measured.append(bank[c.tobytes()])
    return np.stack(measured).reshape(16,-1,30)

def execute_proposals(start,n,models,parent_dir,model_dirs,seed,output):
    with np.load(parent_dir/"legal.npz")as z:legal={k:x for k,x in z.items()}
    with np.load(parent_dir/"plant.npz")as z:state={k:x for k,x in z.items()}
    acts=[np.zeros((n,16,1,4,6),np.float32)]
    for k in models:
        with np.load(model_dirs[k]/"plan.npz")as f:acts.append(f["policy"][start:start+n])
    u=np.concatenate(acts,2)
    assert np.max(abs(u))<.004001 and np.isfinite(u).all()
    values=[]
    for sub in (2,4):
        ms=[]
        for j in range(n):
            ms.append(simulate({k:v[j] for k,v in legal.items()},{k:v[j]for k,v in state.items()},
                               seed,j+start,u[j],sub))
        values.append(np.stack(ms))
    out=np.stack(values)
    assert np.isfinite(out).all()
    save(output/"legs.npz",score=out)
    result(dict(count=n,substeps=[2,4],legs=int(np.prod(out.shape[:-1]))))

def plan():
    verify_graph("finetune",True)
    files=tuple(source_files())+SCRIPTS+("mx_space.py","mx_counts.py","mx_feedback.py",
        DIR/"finetune/summary/done.json",DIR/"learn/summary/done.json")
    jobs={f"p{i}":Task("mx_fork.py",("prefix",ROOT_D,i,i+STEP),files=files)for i in range(0,ND,STEP)}
    pre=tuple(jobs)
    models=tuple("m_"+k for k in C_MODELS)
    for m in C_MODELS:jobs["m_"+m]=Task("mx_descent.py",("choose",m),pre,gpu=6000)
    for i in range(0,ND,STEP):jobs[f"s{i}"]=Task("mx_descent.py",("execute",i),(f"p{i}",*models))
    jobs["summary"]=Task("mx_margin.py",(),tuple(jobs))
    return jobs

if __name__=="__main__":
    out=Path(os.environ["MX_OUT"])
    if sys.argv[1]=="choose":
        x=legal_arrays([dep(f"p{i}")for i in range(0,ND,STEP)])
        a=proposer(sys.argv[2],x)
        save(out/"plan.npz",**a)
        result(dict(name=sys.argv[2],parents=ND,strategies=list(POLICIES)))
    elif sys.argv[1]=="execute":
        i=int(sys.argv[2]);execute_proposals(i,STEP,C_MODELS,dep(f"p{i}"),{k:dep("m_"+k)for k in C_MODELS},ROOT_D,out)
    else:raise ValueError(sys.argv)
