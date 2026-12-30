"""Paired, same-input tests of local shared torque and causal history on the NAD development split only."""
from mx_jxshared import (train_data,scale,SH_FILES,SH_FOLDS,validation_arrays,manifest,get_split,
                         FIELDS,metric,breakdown,asGPU,torch,nn,np,setup,dep,Task,result,verify,verify_graph,
                         DIR,save,export,Path,os,sys,json)
from jx_omx import nine,mapped
from mx_jxomxfit2 import finite_center
from scipy.stats import t as student
KFILES=SH_FILES+("mx_jxshared.py",DIR/"jxshared/summary/done.json")
NAMES=("hybrid","local","identity","asymmetric","free","gain")
SEEDS=(43101,43102,43103)
STEPS=2400
BATCH=400
def node(fold,method,seed):return f"{fold}_{method}_{seed}"

class Shared(nn.Module):
    def __init__(self,name,coef):
        super().__init__();self.name=name
        self.register_buffer("coef",torch.tensor(coef,dtype=torch.float32))
        self.register_buffer("eye",torch.eye(4))
        self.local=nn.Sequential(nn.Linear(14,48),nn.SiLU(),nn.Linear(48,48),nn.SiLU(),nn.Linear(48,1))
        self.pre=nn.Sequential(nn.Linear(60,80),nn.SiLU())
        self.gru=nn.GRU(80,80,batch_first=True,num_layers=1)
        self.read=nn.Sequential(nn.Linear(160+40,96),nn.SiLU(),nn.Linear(96,12))
    def forward(self,x,history,P):
        ids=self.eye[None].expand(x.shape[0],-1,-1)
        if self.name!="identity":ids=ids*0.
        pos=self.local(torch.cat((x,ids),-1)).squeeze(-1)
        neg=self.local(torch.cat((-x,ids),-1)).squeeze(-1)
        base=x@self.coef+.12*(2.*pos if self.name=="asymmetric"else pos-neg)
        seq,_=self.gru(self.pre(history))
        h=self.read(torch.cat((seq[:,-1],seq.mean(1),x.flatten(1)),-1))
        k,offset,gate,direct,load=h.split([4,4,1,2,1],-1)
        prob=torch.sigmoid(gate)
        tau=base*(1.+.40*torch.tanh(k))
        if self.name!="gain":tau=tau+.075*torch.tanh(offset)
        if self.name=="local":tau=base;prob=gate*0.+1.
        if self.name=="free":tau=.25*k
        tau=tau*prob
        f=(P@tau.unsqueeze(-1)).squeeze(-1)
        if self.name=="free":f=2.*torch.cat((direct,load),-1)*prob
        return f,tau,gate,base

    def loss(self,x,h,P,J,y,w):
        f,t,g,b=self(x,h,P)
        if self.name=="local":g=g*0.
        target=(y[:,None,:]@J)[:,0]
        def r(v):return (torch.sqrt(1.+v.square())-1.).mean(1)
        present=(y.square().sum(1,keepdim=True)>1.).to(y)
        loss=r((f-y)/1.5)+.24*r((t-target)/.20)+.16*r((b-target)/.22)
        loss+=.04*nn.functional.binary_cross_entropy_with_logits(g,present,reduction="none")[:,0]
        return (loss*w).mean()

def fit(fold,name,seed,out=None):
    setup(seed)
    d,t,x,(mu,sd),target,coef=train_data(fold)
    z,(a,b)=finite_center(mapped(d))
    values=[asGPU(q)for q in (x,nine(d,z),d["P"],d["J"],target,np.where(t["free"],.35,1.))]
    net=Shared(name,coef).cuda()
    rate=torch.tensor(.0017,device="cuda")
    opt=torch.optim.AdamW(net.parameters(),lr=rate,weight_decay=.002,capturable=True,fused=True)
    n=STEPS if out is not None else 28
    rng=np.random.default_rng(seed);lengths=np.bincount(d["rec"])
    ids=rng.integers(0,len(lengths),size=(n,BATCH))
    ix=np.r_[0,lengths.cumsum()[:-1]][ids]+(rng.random(ids.shape)*lengths[ids]).astype(int)
    np.testing.assert_array_equal(ids,d["rec"][ix])
    ind=torch.as_tensor(ix,device="cuda");idx=torch.empty_like(ind[0])
    def update():
        opt.zero_grad(set_to_none=True)
        v=net.loss(*(q[idx]for q in values));v.backward()
        nn.utils.clip_grad_norm_(net.parameters(),1.,foreach=True)
        opt.step();return v.detach()
    stream=torch.cuda.Stream();stream.wait_stream(torch.cuda.current_stream())
    graph=torch.cuda.CUDAGraph();trace=[]
    with torch.cuda.stream(stream):
        for j in range(5):
            idx.copy_(ind[j]);trace.append(update())
        with torch.cuda.graph(graph,stream=stream):v=update()
        for j in range(5,n):
            if j==n*2//3:rate.fill_(.00042)
            if j==n*9//10:rate.fill_(.00011)
            idx.copy_(ind[j]);graph.replay();trace.append(v.clone())
    torch.cuda.current_stream().wait_stream(stream)
    loss=torch.stack(trace).cpu().numpy()
    assert np.isfinite(loss).all()and loss.std()>0.
    if out is None:return float(loss[-1])
    net.cpu().eval()
    save(out/"stats.npz",mu=mu,sd=sd,zmu=a,zsd=b,coef=coef,loss=loss)
    torch.save(net.state_dict(),out/"state.pt")
    result(dict(method=name,seed=seed,fold=fold,records=len(lengths),steps=len(loss),params=sum(p.numel()for p in net.parameters())))
@torch.no_grad()
def predict(fold,out):
    d=validation_arrays();all_p={};gaps=[]
    for name in NAMES:
        p=[]
        for seed in SEEDS:
            src=dep(node(fold,name,seed))
            with np.load(src/"stats.npz")as s:
                x=scale(d,(s["mu"],s["sd"]))[0]
                z=finite_center(mapped(d),(s["zmu"],s["zsd"]))[0]
                net=Shared(name,s["coef"])
            net.load_state_dict(torch.load(src/"state.pt",map_location="cpu",weights_only=True));net.eval()
            args=[torch.from_numpy(a)for a in (x,nine(d,z),d["P"])]
            f=net(*args)[0]
            gap=(f[:121]-net(*(a[:121]for a in args))[0]).abs().max()
            gaps.append(float(gap));p.append(f.numpy())
        all_p[name]=np.stack(p)
    assert max(gaps)<1.e-4
    save(out/"estimates.npz",**all_p)
    result(dict(fold=fold,max_packet_gap=max(gaps)))
def grade(out):
    d,t=get_split("dev");ids=d["rec"]
    data={k:dict(np.load(dep("predict_"+k)/"estimates.npz"))for k in SH_FOLDS}
    rows=[];trial=[];summary=[];diff=[]
    fields=FIELDS+("magnitude_mse_N2","direction_cost_N2","vector_mse_N2")
    for panel in ("represented","unseen_axis"):
        keep={}
        for name in NAMES:
            groups=[]
            for i in range(96,102):
                direction=manifest()[i].split("/")[-3]
                axis="all"if panel=="represented"else direction.split("_")[1]
                values=[]
                for s,a in zip(SEEDS,data[axis][name]):
                    y=t["force"][ids==i];p=a[ids==i].astype(float)
                    v=np.r_[metric(y,p,a[ids==i+6].astype(float)),breakdown(y,p)]
                    values.append(v)
                    trial.append(dict(panel=panel,method=name,direction=direction,seed=s,**dict(zip(fields,v))))
                rows.append(dict(panel=panel,method=name,direction=direction,**dict(zip(fields,np.mean(values,0)))))
                groups.append(values)
            mat=np.array(groups);keep[name]=mat.mean(1)
            by=mat.mean(0)[:,0]
            summary.append(dict(panel=panel,method=name,n=6,min_seed=by.min(),max_seed=by.max(),
                           **dict(zip(fields,mat.mean((0,1))))))
        for name in ("hybrid","gain"):
            for ref in NAMES:
                if ref==name:continue
                delta=keep[name]-keep[ref]
                for j in (0,1,2,7):
                    v=delta[:,j];loo=(v.sum()-v)/5
                    diff.append(dict(panel=panel,method=name,reference=ref,measure=fields[j],n=len(v),
                                delta=v.mean(),lower=int((v<0).sum()),without_one_min=loo.min(),without_one_max=loo.max()))
    for k,r in (("summary",summary),("detail",rows),("seeds",trial),("pairs",diff)):export(out/(k+".csv"),r)
    fits=[json.loads((dep(node(f,m,s))/"result.json").read_text())for s in SEEDS for m in NAMES for f in SH_FOLDS]
    assert len(set(r["params"]for r in fits))==1
    result(dict(fits=len(fits),params=fits[0]["params"],seeds=SEEDS,folds=SH_FOLDS,steps=STEPS,
           frames=int((~t["free"]).sum()),max_gap=max(json.loads((dep("predict_"+k)/"result.json").read_text())["max_packet_gap"]for k in SH_FOLDS)))
def plan():
    verify_graph("jxshared",True)
    jobs={node(f,m,s):Task("mx_kvomx.py",("fit",f,m,s),files=KFILES,gpu=2300)for s in SEEDS for m in NAMES for f in SH_FOLDS}
    for f in SH_FOLDS:jobs["predict_"+f]=Task("mx_kvomx.py",("predict",f),tuple(node(f,m,s)for m in NAMES for s in SEEDS))
    jobs["summary"]=Task("mx_kvomx.py",("summary",),tuple(jobs))
    return jobs
if __name__=="__main__":
    key=sys.argv[1];out=Path(os.environ["MX_OUT"])
    if key=="fit":fit(sys.argv[2],sys.argv[3],int(sys.argv[4]),out)
    elif key=="predict":predict(sys.argv[2],out)
    else:grade(out)
