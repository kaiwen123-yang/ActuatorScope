"""Train through a candidate's own feedback, with equal data and intervention budgets."""
from mx_choice import *
from mx_belief import SCALE_LABEL,Model
from mx_flow import verify_graph,Task
from mx_train import SEEDS
import time

VARIANTS=("hybrid","gru","attention","residual")
LOSSES=("trace","pair")
NITER=1280
BS=160

def load_pack(mode,subset=None):
    b=[]
    size=768 if mode=="fit" else 128
    ids=range(size) if subset is None else subset
    for i in ids:
        if i%8==0 or not b:
            root=verify(DIR/"branches"/f"{mode}_{i//8*8}")
        with np.load(root/f"p{i}.npz") as z:
            b.append({k:z[k] for k in z.files})
    return {k:np.stack([a[k] for a in b]) for k in b[0]}

class Pool:
    def __init__(self,mode="fit",pilot=False):
        # [parent,task/time,mechanism,law,action,...]
        data=load_pack(mode,range(8) if pilot else None)
        self.n=len(data["past"])
        self.x={k:torch.from_numpy(a.reshape(self.n*8,2,*a.shape[2:])).cuda() for k,a in data.items()}
        self.law=torch.tensor(LAW,dtype=torch.float32,device="cuda")
        self.actions=torch.tensor(OPTIONS,dtype=torch.float32,device="cuda")
        self.scale=torch.tensor(SCALE_LABEL,dtype=torch.float32,device="cuda")
        self.weights=torch.ones(39,device="cuda")
        self.weights[26:]=.25;self.weights[24:26]=2.;self.weights[38]=.6
        self.row=torch.arange(BS,device="cuda")
        self.mech=torch.arange(2,device="cuda")
    def loss(self,m,idx,law,version):
        context={k:self.x[k][idx].reshape(-1,*self.x[k].shape[2:]).repeat_interleave(5,0)
                 for k in VALKEY}
        label=self.x["y"][idx[:,None],self.mech[None,:],law[:,None]]
        # No recorded future command is an input. Even during training the network closes the loop.
        y,u,err=calc(context,self.law[law].repeat_interleave(10),self.actions.repeat(2*BS),m)
        y=y.reshape(BS,2,5,4,39)
        delta=(y-label)/self.scale
        mask=self.weights.repeat(BS,1)
        brake=(self.x["task"][idx,0]==1)
        mask[:,25]*=~brake;mask[:,38]*=~brake
        def avg(d):
            val=torch.nn.functional.smooth_l1_loss(d,torch.zeros_like(d),reduction="none")
            return (val*mask[:,None,None,None,:]).mean()
        single=avg(delta)
        act=delta[:,:,1:]-delta[:,:,:1]
        interaction=act[:,1:]-act[:,:1]
        # When both mechanisms have identical evidence, the response difference is forced to zero.
        # The factual and within-mechanism action terms still train.
        action=avg(act)
        dual=avg(interaction)
        full=single if version=="trace" else single+.7*action+.35*dual
        return full,torch.stack((single.detach(),action.detach(),dual.detach()))

def fit(kind,version,seed,pilot=False):
    setup(seed)
    assert version in LOSSES and kind in VARIANTS
    start=time.monotonic()
    path=Path(os.environ["MX_OUT"])
    m=model(kind,seed,"cuda").train()
    steps=20 if pilot else NITER
    pool=Pool(pilot=pilot)
    rng=np.random.default_rng([seed,7221])
    sample=torch.tensor(rng.integers(0,pool.n*8,(steps,BS)),device="cuda")
    law=torch.tensor(rng.integers(0,2,(steps,BS)),device="cuda")
    ii=torch.empty_like(sample[0]);ll=torch.empty_like(law[0])
    opt=torch.optim.AdamW(m.parameters(),lr=.00045,weight_decay=1.e-4,capturable=True,fused=True)
    def update():
        opt.zero_grad(set_to_none=True)
        loss,terms=pool.loss(m,ii,ll,version)
        loss.backward()
        norm=torch.nn.utils.clip_grad_norm_(m.parameters(),1.,foreach=True)
        opt.step()
        return torch.cat((terms,norm.reshape(1)))
    g=torch.cuda.CUDAGraph();logs=[]
    s=torch.cuda.Stream();s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for j in range(4):
            ii.copy_(sample[j]);ll.copy_(law[j]);logs.append(update())
        with torch.cuda.graph(g,stream=s):log=update()
        for j in range(4,steps):
            ii.copy_(sample[j]);ll.copy_(law[j])
            g.replay()
            logs.append(log.clone())
            if (j+1)%320==0 or j+1==steps:
                vals=torch.stack(logs[-80:]).mean(0).cpu().tolist()
                print(j+1,vals,round(time.monotonic()-start,3),flush=True)
                assert np.isfinite(vals).all()
                if (j+1)%640==0 or j+1==steps:
                    tmp=path/"fit.tmp"
                    torch.save(dict(state=m.state_dict(),opt=opt.state_dict(),kind=kind,mode=version,seed=seed,
                                    steps=j+1),tmp)
                    tmp.replace(path/"trained.pt")
    torch.cuda.current_stream().wait_stream(s)
    hist=torch.stack(logs).cpu().numpy()
    assert len(hist)==steps and np.isfinite(hist).all() and (hist[:,3]>0.).all()
    assert {int(t["step"].item())for t in opt.state.values()}=={steps}
    m.eval()
    b=torch.load(path/"trained.pt",weights_only=True,map_location="cpu")
    n=Model(kind);n.load_state_dict(b["state"]);n.cuda().eval()
    with torch.no_grad():
        before=pool.loss(m,ii,ll,version)[1];after=pool.loss(n,ii,ll,version)[1]
        assert torch.equal(before,after)
    save(path/"loss.npz",loss=hist)
    result(dict(seed=seed,kind=kind,mode=version,updates=steps,parents=pool.n,intervals=BS*10*steps,
                seconds=time.monotonic()-start,peak=torch.cuda.max_memory_allocated(),
                start=hist[0].tolist(),end=hist[-80:].mean(0).tolist()))

def plan():
    verify_graph("learn",True);verify_graph("branches",True)
    files=tuple(source_files())+tuple(f"mx_{n}.py"for n in ("linear","policy","tasks","roll","pack",
        "train","test","learn","belief","choice","fork","branches"))+(
          DIR/"learn/summary/done.json",DIR/"branches/summary/done.json")
    jobs={}
    for name in VARIANTS:
        jobs["pilot_"+name]=Task("mx_finetune.py",(name,"pair",SEEDS[0],"pilot"),files=files,gpu=3200)
    for seed,m,v in it.product(SEEDS,VARIANTS,LOSSES):
        jobs[f"{m}_{v}_{seed}"]=Task("mx_finetune.py",(m,v,seed,"full"),("pilot_"+m,),gpu=5800)
    jobs["summary"]=Task("mx_finetune.py",("summary",),tuple(jobs))
    return jobs

if __name__=="__main__":
    if sys.argv[1]=="summary":
        trials=[json.loads((dep(k)/"result.json").read_text()) for k in json.loads(os.environ["MX_DEPS"]) if not k.startswith("pilot")]
        assert len(trials)==24 and all(v["updates"]==NITER for v in trials)
        for seed,k in it.product(SEEDS,VARIANTS):
            a,b=[x["start"] for x in trials if x["seed"]==seed and x["kind"]==k]
            np.testing.assert_allclose(a[:3],b[:3],rtol=1.e-4,atol=1.e-6)
        result(dict(trials=trials,updates=sum(t["updates"]for t in trials)))
    else:fit(sys.argv[1],sys.argv[2],int(sys.argv[3]),sys.argv[4]=="pilot")
