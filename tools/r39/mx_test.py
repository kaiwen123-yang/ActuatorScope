"""P1 at a common issue time. The tape of later control outputs is conditional input only."""
from mx_train import *
from mx_learn import NAMES,SEEDSET
from mx_flow import verify_graph,Task
from collections import defaultdict

MODELS=("linear",)+NAMES
METRICS=("q_mrad","i_A","shaft_Nm","speed_rad_s","net_N","contact_N","Imax_A","Tmax_Nm","Fmax_N")
SELECT={"q_mrad":(0,6,1000.),"i_A":(6,12,1.),"shaft_Nm":(12,18,1.),"speed_rad_s":(18,24,1.),
        "net_N":(24,25,1.),"contact_N":(25,26,1.),"Imax_A":(26,32,1.),"Tmax_Nm":(32,38,1.),"Fmax_N":(38,39,1.)}
BASELINES=("linear","raw","gru","transformer","residual","uonly","fonly","attention")

def model(kind,seed,device="cuda"):
    if kind=="linear":return None
    path=verify(DIR/"learn"/f"{kind}_{seed}")/"training.pt"
    ckpt=torch.load(path,weights_only=True,map_location="cpu")
    assert ckpt["steps"]==2304 and ckpt["kind"]==kind and ckpt["seed"]==seed
    m=Model(kind)
    m.load_state_dict(ckpt["state"])
    return m.to(device).eval()

def infer(m,past,cfg,mat,cmd):
    if m is not None:return m(past,cfg,mat,cmd)
    x=physical(past,cfg,mat)
    y=[]
    for u in cmd.unbind(1):
        x,a=physical_step(x,u,mat,cfg[:,6:12]);y.append(a)
    return torch.stack(y,1)

def validate_inputs(d):
    assert d.ntime==9920
    assert d.idx.min()==0 and d.idx.max()==len(d.config)-1
    assert int((d.length[:,None]-d.cut[d.kind]).min())>=STEPS+1
    assert len(torch.unique(d.parent))==64

@torch.no_grad()
def predict(kind,out):
    setup(39075)
    d=Tape("study");validate_inputs(d)
    rows=torch.arange(d.ntime,device=d.device).repeat_interleave(16)
    cuts=d.cut[d.kind].flatten()
    parents=d.parent[rows].cpu().numpy()
    types=d.kind[rows].cpu().numpy()
    store=[]
    for seed in (SEEDSET if kind!="linear" else [0]):
        m=model(kind,seed)
        chunks=[]
        for left in range(0,len(rows),4096):
            row=rows[left:left+4096];t=cuts[left:left+4096]
            past,cfg,mat,cmd,y=d.get(row,t)
            yh=infer(m,past,cfg,mat,cmd)
            assert torch.isfinite(yh).all()
            if left==0:
                # Future commands after the first may not alter first-step prediction.
                alt=cmd.clone();alt[:,1:]-=.02
                future=infer(m,past,cfg,mat,alt)
                torch.testing.assert_close(future[:,0],yh[:,0],rtol=0,atol=0)
                assert not torch.equal(future[:,1],yh[:,1])
            gap=yh-y[:,:,:yh.shape[-1]]
            err=torch.stack([(gap[:,:,a:b]*scale).square().mean(2)
                   for a,b,scale in SELECT.values() if b<=gap.shape[-1]],2)
            chunks.append(err.cpu().numpy())
        val=np.concatenate(chunks)
        assert val.shape[:2]==(158720,4) and np.isfinite(val).all()
        # RMS over a parent's trajectories, cuts and axes first. Do not pool methods' seeds.
        for k,task in enumerate(TASKS):
            for i in np.unique(parents[types==k]):
                select=(parents==i)&(types==k)
                v=val[select].astype(float)
                for rank,ix in (("1",0),("4",3),("path",slice(None))):
                    z=np.sqrt(v[:,ix].reshape(-1,val.shape[-1]).mean(0))
                    store.append(dict(task=task,parent=i,model=kind,seed=seed,h=rank,
                        cuts=int(select.sum()),**{label:(float(z[j]) if j<len(z) and not
                        (task=="brake" and label in ("contact_N","Fmax_N")) else "") for j,label in enumerate(METRICS)}))
        print(kind,seed,len(val),flush=True)
    export(out/"eval.csv",store)
    result(dict(kind=kind,parents=len(groups(store)),rows=len(store),cuts=len(rows)))

def groups(s):
    return set(int(v["parent"]) for v in s)

def combine_eval(out):
    bag=defaultdict(list)
    for name in MODELS:
        with (dep(name)/"eval.csv").open() as f:
            for r in csv.DictReader(f):
                for k in METRICS:
                    if r[k]!="":bag[r["task"],r["model"],r["h"],k,int(r["parent"])].append(float(r[k]))
    means=[];pairs=[];keep={}
    for (task,name,h,k,i),x in bag.items():
        assert len(x)==(1 if name=="linear" else 3)
        keep.setdefault((task,h,k,name),{})[i]=np.mean(x)
    for task,h,k,name in sorted(keep):
        v=keep[task,h,k,name]
        n=32 if task=="pad" else 64
        assert sorted(v)==list(range(n))
        a=np.array([v[i] for i in range(n)])
        means.append(dict(task=task,h=h,metric=k,model=name,n=n,mean=a.mean(),median=np.median(a),
                          p95=np.percentile(a,95),worst=a.max()))
        if name=="hybrid" or h=="1":continue
        x=keep[task,h,k,"hybrid"]
        z=np.array([x[i] for i in range(n)])-a
        pairs.append(dict(task=task,h=h,metric=k,base=name,n=n,difference=z.mean(),
                          lower_count=int((z<0).sum()),sd=z.std(ddof=1),worst=z.max()))
    from scipy.stats import t
    for r in pairs:
        half=t.ppf(1-.025/len(pairs),df=r["n"]-1)*r["sd"]/np.sqrt(r["n"])
        r.update(low=r["difference"]-half,high=r["difference"]+half)
    export(out/"forecast.csv",means);export(out/"forecast_pairs.csv",pairs)
    result(dict(means=len(means),pairs=len(pairs),methods=len(MODELS),simulated=True))

def plan():
    verify_graph("learn",True)
    verify_graph("folds",True)
    files=tuple(source_files())+("mx_train.py","mx_linear.py","mx_belief.py","mx_pack.py",
            "mx_roll.py","mx_tasks.py","mx_policy.py","mx_learn.py",DIR/"learn/summary/done.json",
            DIR/"folds/summary/done.json")
    graph={m:Task("mx_test.py",(m,),files=files,gpu=4500) for m in MODELS}
    graph["summary"]=Task("mx_test.py",("score",),tuple(graph))
    return graph

if __name__=="__main__":
    out=Path(os.environ["MX_OUT"])
    if sys.argv[1]=="score":combine_eval(out)
    else:predict(sys.argv[1],out)
