"""Estimate candidate differences with and without a paired mechanism/action interaction loss."""
from mx_dxcviews import *
C_FIT_FILES=VIEW_FILES+("mx_dxcviews.py","dx_crossfit.py",DIR/"dxcviews/summary/done.json")
B_C=80
N_C=2048
def c_inputs(split,kind,need="both"):
    assert need in ("features","labels","both")
    p=verify(DIR/f"dxcviews/{split}_{kind}")
    with np.load(p/"features.npz")as q:
        target=q["target"]
        data=dict(x=q["x"],direct=q["direct"])if need!="labels"else None
    if need=="features":return data,None
    y=[]
    for key in chunks_c(split):
        folder=verify(DIR/f"dxcross/{key}",False)
        with np.load(folder/"targets.npz")as f:y.append(f["response"])
    a=np.concatenate(y)
    return data,dict(response=a,effect=outcome_change(a,target),target=target)

def new_head():
    return nn.Sequential(nn.Linear(C_WIDTH,128),nn.SiLU(),nn.Linear(128,96),nn.SiLU(),nn.Linear(96,34))

def response_loss(net,x,z,w,paired,report=False):
    v=net(x).reshape(*x.shape[:-1],2,17)
    e=v-z
    if report:return torch.stack([e[...,0].square().mean().sqrt(),
              (e[:,1]-e[:,0])[...,0].square().mean().sqrt(),e[...,5:].square().mean().sqrt()])
    m=((torch.sqrt(1.+e*e)-1.)*w).mean()
    if paired:
        g=e[:,1]-e[:,0]
        m+=.65*((torch.sqrt(1.+g*g)-1.)*w).mean()
    return m
def training_data(split,kind):
    assert split in ("train","tune")
    d,t=c_inputs(split,kind)
    return torch.as_tensor(d["x"],device="cuda"),torch.as_tensor(t["effect"]/C_SIG,device="cuda",dtype=torch.float32)

def train_head(kind,method,seed,out,inputs=training_data,pilot=False):
    assert method in ("delta","paired")
    setup(seed)
    started=time.perf_counter()
    x,y=inputs("train",kind)
    vx,vy=inputs("tune",kind)if not pilot else (x,y)
    model=new_head().cuda()
    w=torch.as_tensor(C_TARGET,device="cuda",dtype=torch.float32)
    rate=torch.tensor(.0016,device="cuda")
    opt=torch.optim.AdamW(model.parameters(),lr=rate,fused=True,capturable=True,weight_decay=.0005)
    count=32 if pilot else N_C
    indices=torch.as_tensor(np.random.default_rng(seed).integers(len(x),size=(count,B_C)),device="cuda")
    at=torch.empty_like(indices[0]);logs=[];validation=[]
    def step():
        opt.zero_grad(set_to_none=True)
        loss=response_loss(model,x[at],y[at],w,method=="paired")
        loss.backward()
        grad=nn.utils.clip_grad_norm_(model.parameters(),1.,foreach=True)
        opt.step()
        return torch.stack([loss.detach(),grad.detach()])
    graph=torch.cuda.CUDAGraph()
    st=torch.cuda.Stream();st.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(st):
        for j in range(4):
            at.copy_(indices[j]);logs.append(step())
        with torch.cuda.graph(graph,stream=st):stats=step()
        for j in range(4,count):
            if j==count*2//3:rate.fill_(.00044)
            if j==count*9//10:rate.fill_(.00013)
            at.copy_(indices[j]);graph.replay();logs.append(stats.clone())
            if (j+1)%512==0 or j+1==count:
                with torch.no_grad():metrics=response_loss(model,vx,vy,w,False,True).tolist()
                print(kind,method,seed,j+1,np.round(metrics,5),round(time.perf_counter()-started,1),flush=True)
                validation.append(metrics)
    torch.cuda.current_stream().wait_stream(st)
    a=torch.stack(logs).cpu().numpy()
    assert np.isfinite(a).all()and np.isfinite(validation).all()and np.std(a[:,0])>0.
    if out:
        weights={k:v.detach().cpu().numpy()for k,v in model.state_dict().items()}
        save(out/"head.npz",**weights)
        save(out/"curve.npz",training=a)
        result(dict(source=kind,variant=method,seed=seed,parents=len(x),tune=len(vx),
                   params=sum(q.numel()for q in model.parameters()),iterations=count,
                   tune_normalized=validation,tail=float(a[-128:,0].mean()),seconds=time.perf_counter()-started))
    return model

def c_key(k,m,s):return k+"_"+m+"_"+str(s)
def c_weights(k,m,s=C_SEEDS[0]):
    return dict(np.load(verify(DIR/"dxcfit"/c_key(k,m,s))/"head.npz"))
def as_head(w):
    model=new_head()
    model.load_state_dict({k:torch.as_tensor(v)for k,v in w.items()})
    return model.eval()
