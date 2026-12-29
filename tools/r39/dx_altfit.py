"""Matched training for memory and data-source ablations of the fixed state/action interfaces."""
from dx_duoscore import *
AFILES=D_FILES+("mx_dxduoscore.py","dx_altfit.py",DIR/"dxduoscore/summary/done.json")
def train_alternative(make,loader,kind,seed,out,pilot=False):
    # Follow the DX32 final-step schedule, including draw order and the same training parents.
    setup(seed);started=time.perf_counter()
    x,y=loader("train",pilot)
    dv,tv=(x,y)if pilot else loader("tune",False)
    model=make(kind).cuda()
    lr=torch.tensor(.0017,device="cuda")
    optimizer=torch.optim.AdamW(model.parameters(),lr=lr,weight_decay=.0005,fused=True,capturable=True)
    steps=32 if pilot else U_STEPS
    ids=np.random.default_rng(seed).integers(0,len(x["x"]),(steps,U_BATCH))
    indexes=torch.tensor(ids,device="cuda")
    at=torch.empty_like(indexes[0])
    def step():
        optimizer.zero_grad(set_to_none=True)
        objective=model.loss({n:v[at]for n,v in x.items()},{n:v[at]for n,v in y.items()})
        objective.backward()
        norm=nn.utils.clip_grad_norm_(model.parameters(),1.,foreach=True)
        optimizer.step()
        return torch.stack([objective.detach(),norm.detach()])
    graph=torch.cuda.CUDAGraph();scores=[];logs=[]
    stream=torch.cuda.Stream();stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for i in range(5):
            at.copy_(indexes[i]);logs.append(step())
        with torch.cuda.graph(graph,stream=stream):u=step()
        for i in range(5,steps):
            if i==steps*2//3:lr.fill_(.00049)
            if i==steps*9//10:lr.fill_(.00014)
            at.copy_(indexes[i]);graph.replay();logs.append(u.clone())
            if (i+1)%768==0 or i==steps-1:
                with torch.no_grad():s=model.loss(dv,tv,True).tolist()
                scores.append(s)
                print(kind,seed,i+1,np.round(s,5),round(time.perf_counter()-started,1),flush=True)
    torch.cuda.current_stream().wait_stream(stream)
    a=torch.stack(logs).cpu().numpy()
    assert np.isfinite(a).all()and np.isfinite(scores).all()and np.std(a[:,0])>0.
    if out:
        torch.save(model.cpu().state_dict(),out/"weights.pt")
        save(out/"training.npz",logs=a)
        result(dict(kind=kind,seed=seed,steps=steps,batch_parents=U_BATCH,params=sum(p.numel()for p in model.parameters()),
           parents=len(x["x"]),tune=scores,tail=float(a[-128:,0].mean()),
           memory_MB=torch.cuda.max_memory_reserved()/1.e6,seconds=time.perf_counter()-started))
    return model

def model_at(k,folder,make=Duo):
    model=make(k)
    model.load_state_dict(torch.load(folder/"weights.pt",map_location="cpu",weights_only=True))
    return model.eval()

@torch.no_grad()
def emit_batch(net,batch,check=True):
    shape=batch["x"].shape[:3]
    d=flatten_data(tens(batch,"cpu"))
    pred=[];checks=[]
    for j in range(0,len(d["x"]),48):
        z=net({k:v[j:j+48]for k,v in d.items()})
        pred.append(tuple(t.detach().numpy()for t in z[:3]))
    state,theta,response=[np.concatenate(v)for v in zip(*pred)]
    if check:
        for n in (1,7,15,25,33,45,60):
            y=net({k:v[:12,:n]for k,v in d.items()})
            for j,expected in enumerate((state,theta,response)):
                checks.append(abs(y[j].numpy()-expected[:12,:n]).max())
        assert max(checks)<1.e-4,max(checks)
    return state.reshape(*shape,14),theta.reshape(*shape,7),response.reshape(*shape,4,16),float(max(checks,default=0.))

def compare_models(metrics,methods):
    scores=[];tests=[];families=[]
    for k,v in metrics.items():
        for g,q in partitions(v):
            scores.append(dict(method=k,group=g,n=len(q),**recorded_metrics(k,q.mean(0))))
    for lhs,rhs in methods:
        for g,x in partitions(metrics[lhs]-metrics[rhs]):
            if g not in ("all","nonbase","steady","servo","electrical","varying","missing","simultaneous"):continue
            for key in ("force_N","shaft_Nm","committed_mean_N","branch_track_N","effect_force_N","regret"):
                families.append((dict(method=lhs,base=rhs,group=g,metric=key),x[:,FIELDS_D.index(key)]))
    for meta,x in families:
        half=student.ppf(1.-.025/len(families),len(x)-1)*x.std(ddof=1)/np.sqrt(len(x))
        tests.append(dict(**meta,n=len(x),delta=x.mean(),lo=x.mean()-half,hi=x.mean()+half,better=int(sum(x<0.))))
    return scores,tests
