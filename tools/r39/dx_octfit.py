"""Equal-data recurrent estimators trained on physical octets, preserving the one-packet causal API."""
from mx_dxoctet import *
from dx_altfit import *
from dx_duocpu import Predictor
OF_FILES=OCT_FILES+AFILES+("mx_dxoctet.py","dx_octfit.py","dx_duocpu.py",DIR/"dxoctet/summary/done.json")
# Base losses, paired differences, and task-dependent penalties remain separate comparisons.
OCT_KIND={"plain":"plain","plain_pair":"plain","feature":"gate_features","feature_pair":"gate_features",
          "coupled":"gate_linked","coupled_pair":"gate_linked","coupled_band":"gate_linked",
          "feature_band":"gate_features"}
OCT_SEEDS=(41601,41602,41603)
OCT_BATCH=20
OCT_STEPS=3072
OCT_ALPHA=.20
OCT_CODE=("plain","feature","coupled")
OCT_LIN="ridge_split"
OCT_TASK=("all","drive","surface","command","driver_and_action","surface_and_action")

def read_group(name,mode="both"):
    p=verify(DIR/"dxoctet"/name,False)
    assert mode in ("both","features","labels")
    d,t,m=None,None,None
    if mode!="labels":
        with np.load(p/"x.npz")as a:d=dict(a)
        assert tuple(d)==X_D
    if mode!="features":
        with np.load(p/"labels.npz")as a:
            t={k:a[k]for k in ("state","theta","response")}
            m=a["meta"]
        np.testing.assert_array_equal(m[:,:,1:4],np.broadcast_to(OCT_CELLS,m[:,:,1:4].shape))
    return d,t,m

def array_oct(split,mode="both",count=None):
    names=oct_jobs(split)[:count]
    a,b,c=zip(*(read_group(k,mode)for k in names))
    def join(s):
        return {k:np.concatenate([v[k]for v in s])for k in s[0]}if s[0]is not None else None
    if c[0]is not None:
        c=np.concatenate(c)
        np.testing.assert_array_equal(c[:,0,0],np.arange(len(c)))
    else:c=None
    return join(a),join(b),c

def memory_kernel(n=LEN_D,alpha=OCT_ALPHA):
    lag=np.arange(n)[:,None]-np.arange(n)
    return np.where(lag>=0,alpha*(1.-alpha)**np.maximum(lag,0),0.)

def correction_contrasts():
    # All one-factor differences and two separate families of four-cell interactions.
    drives=np.array(OCT_CELLS)
    def face(indices):
        other=[i for i in range(3)if i not in indices]
        rows=[]
        for key in product((0,1),repeat=len(other)):
            mask=(drives[:,other]==np.asarray(key)).all(1)
            sign=np.prod(2*drives[:,indices]-1,1)
            rows.append(mask*sign)
        return np.asarray(rows,dtype=float)
    out=np.vstack([face([j])for j in range(3)]+[face([0,2]),face([1,2])])
    assert out.shape==(16,8)and not out.sum(1).any()
    return out

class FactorNet(Duo):
    def __init__(self,method):
        super().__init__(OCT_KIND[method])
        self.method=method
        self.register_buffer("diffs",torch.tensor(correction_contrasts(),dtype=torch.float32))
        self.register_buffer("kernel",torch.tensor(memory_kernel(),dtype=torch.float32))
        norm=np.r_[.16,.15,np.repeat(.005,6),np.repeat(.025,6)]
        self.register_buffer("unit",torch.tensor(norm,dtype=torch.float32))
    def loss(self,inputs,labels,report=False):
        obs=flatten_data(inputs);truth=flatten_data(labels)
        y,theta,f,_=self(obs)
        e=y-truth["state"];q=f-truth["response"];a=q[:,:,2:]-q[:,:,1:2]
        h=theta-truth["theta"]
        if report:
            return torch.stack([v.square().mean().sqrt()for v in
                (e[:,:,0],e[:,:,2:8],e[:,:,8:14],h[:,:,0],h[:,:,1:],q[:,:,0,0],q[:,:,1:,1],a[:,:,:,0])])
        def robust(z):return torch.sqrt(1.+z.square())-1.
        # All methods receive identical targets, including the latent auxiliary labels.
        loss=(robust(e/self.sx)*self.wx).mean()+.45*(robust(q/self.sr)*self.wr).mean()
        loss+=.22*(robust(a/self.se)*self.wr).mean()+.18*robust(h).mean()
        if "_"not in self.method:return loss
        assert inputs["x"].shape[1]==8 and e.shape[1]==LEN_D
        def contrast(z):
            matrix=z.reshape(-1,8,LEN_D,z.shape[-1])
            return (self.diffs@matrix.flatten(2)).reshape(-1,16,LEN_D,z.shape[-1])
        # Joint state differences and action-effect differences are different estimands.
        state=contrast(e/self.unit)
        action=contrast(a[:,:,:,0]/.045)
        loss+=.15*robust(state).mean()+.10*robust(action).mean()
        if self.method.endswith("_band"):
            local=obs["aux"][:,:,23]
            target=truth["state"][:,:,0]
            slow=(y[:,:,0]-local)@self.kernel.T
            signal=local+slow
            ctl=signal-target
            own=contrast(ctl.unsqueeze(-1))[:,8:12]
            # Preserve actuation response, penalise integrator drift over observed contact.
            err=ctl[:,14:50]
            loss+=.24*robust(err/.10).mean()+.15*robust(own[:,:,14:50]/.04).mean()
            loss+=.12*robust(err.mean(1)/.035).mean()
        return loss

def cpu_weights(model):
    k=model.kind
    out={p:t.detach().cpu().numpy()for p,t in model.state_dict().items()if p not in ("diffs","kernel","unit")}
    out["switch"]=np.array([k in USE_DIRECTIONS,k in APPLY_MECH,k in USE_ROLL,k in BLEND_D],dtype=np.int8)
    return out

def match_packet(model,x):
    # Both numerical implementations must agree on every head, not just observed force.
    model=model.cpu().eval()
    b={k:v[:1]for k,v in x.items()}
    s,t,y,gap=emit_batch(model,b)
    dev=cpu_weights(model);peak=np.zeros(3)
    for j in (0,7):
        stream=Predictor(model.kind,{model.kind:dev})
        for k in range(LEN_D):
            state,branch,theta=stream.forward({n:v[0,j,k]for n,v in b.items()})
            peak=np.maximum(peak,[abs(state-s[0,j,k]).max(),abs(theta-t[0,j,k]).max(),abs(branch-y[0,j,k]).max()])
    assert peak.max()<2.e-4,peak
    with torch.no_grad():
        d=flatten_data(tens(b,"cpu"))
        z=dict(d,act=-d["act"],forecast=d["forecast"].flip(2))
        u=model(d);v=model(z)
        for j in (0,1,3):torch.testing.assert_close(u[j],v[j],rtol=0.,atol=0.)
    return gap,peak
def learn_oct(method,seed,out=None,pilot=False):
    setup(seed);began=time.perf_counter()
    a,b,_=array_oct("train",count=2 if pilot else None)
    x,y=tens(a),tens(b)
    sample={k:v[:1].copy()for k,v in a.items()}
    del a,b
    dv,tv=compute_sets("tune",True)
    model=FactorNet(method).cuda()
    lr=torch.tensor(.0017,device="cuda")
    opt=torch.optim.AdamW(model.parameters(),lr=lr,weight_decay=.0005,fused=True,capturable=True)
    steps=24 if pilot else OCT_STEPS
    ids=np.random.default_rng(seed).integers(0,len(x["x"]),(steps,OCT_BATCH))
    idx=torch.tensor(ids,device="cuda")
    at=torch.empty_like(idx[0])
    def step():
        opt.zero_grad(set_to_none=True)
        v=model.loss({k:t[at]for k,t in x.items()},{k:t[at]for k,t in y.items()})
        v.backward()
        norm=nn.utils.clip_grad_norm_(model.parameters(),1.,foreach=True)
        opt.step()
        return torch.stack([v.detach(),norm.detach()])
    graph=torch.cuda.CUDAGraph()
    stream=torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    scores=[];logs=[]
    with torch.cuda.stream(stream):
        for i in range(5):
            at.copy_(idx[i]);logs.append(step())
        with torch.cuda.graph(graph,stream=stream):u=step()
        for i in range(5,steps):
            if i==steps*2//3:lr.fill_(.00049)
            if i==steps*9//10:lr.fill_(.00014)
            at.copy_(idx[i]);graph.replay();logs.append(u.clone())
            if (i+1)%768==0 or i==steps-1:
                with torch.no_grad():s=model.loss(dv,tv,True).tolist()
                scores.append(s)
                print(method,seed,i+1,np.round(s,5),round(time.perf_counter()-began,1),flush=True)
    torch.cuda.current_stream().wait_stream(stream)
    history=torch.stack(logs).cpu().numpy()
    assert np.std(history[:,0])>0. and np.isfinite(history).all()and np.isfinite(scores).all()
    gap,peak=match_packet(model,sample)
    if out:
        torch.save(model.state_dict(),out/"weights.pt")
        save(out/"packet.npz",**cpu_weights(model))
        save(out/"training.npz",logs=history)
        result(dict(method=method,seed=seed,updates=steps,parents_per_step=OCT_BATCH,parents=len(x["x"]),
            params=sum(p.numel()for p in model.parameters()),final=float(history[-128:,0].mean()),
            diagnostic=scores,prefix=gap,packet=peak.tolist(),mb=torch.cuda.max_memory_reserved()/1.e6,
            seconds=time.perf_counter()-began))

def oct_ridge(out):
    setup(41650)
    matrices=[[0.,0.,0]for _ in range(2)]
    for name in oct_jobs("train"):
        d,t,_=read_group(name)
        z,q=regressors(d,OCT_LIN)
        for m,(f,v)in enumerate(((z,t["state"]-d["prior"]),(q,(t["response"]-d["forecast"]).reshape(*q.shape[:-1],64)))):
            A=torch.as_tensor(f.reshape(-1,f.shape[-1]),device="cuda",dtype=torch.float64)
            b=torch.as_tensor(v.reshape(-1,v.shape[-1]),device="cuda",dtype=torch.float64)
            matrices[m][0]+=A.T@A;matrices[m][1]+=A.T@b;matrices[m][2]+=len(A)
    weights=[]
    for H,R,n in matrices:
        assert n==1024*8*63
        weights.append([torch.linalg.solve(H+v*n*torch.eye(len(H),device="cuda",dtype=torch.float64),R).cpu().numpy()for v in REG_GRID])
    losses=np.zeros((2,len(REG_GRID)),float)
    n=0
    for name in parts_d("tune"):
        p=verify(DIR/"dxduet"/name,False)
        with np.load(p/"legal.npz")as f:d=dict(f)
        with np.load(p/"labels.npz")as t:
            z,q=regressors(d,OCT_LIN)
            for m,(x,v,w)in enumerate(((z,t["state"]-d["prior"],SIG_D),
                       (q,(t["response"]-d["forecast"]).reshape(*q.shape[:-1],64),np.tile(SIG_R,4)))):
                for j,c in enumerate(weights[m]):losses[m,j]+=np.sum(np.square((x@c-v)/w))/len(w)
        n+=int(np.prod(z.shape[:-1]))
    pick=losses.argmin(1)
    assert np.isfinite(losses).all()
    save(out/"packet.npz",state=weights[0][pick[0]],action=weights[1][pick[1]],scale=SIG_R)
    result(dict(reg=REG_GRID,chosen=pick.tolist(),tune_n=n,errors=(losses/n).tolist(),width=[len(t[0])for t in matrices]))
