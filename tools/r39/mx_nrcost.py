"""Severity-weighted supervised risk heads. All weights and scales are fitted on 4050011.
Raw and screened stimuli use separate denominators so reverse actions cannot dominate the batch.
"""
from mx_nrgrade import *
from mx_nrtrade import rates_nr
MODES=("mild","heavy","motor")
PENALTY={"mild":.25,"heavy":.60,"motor":.50}
COST_SRC=FITFILES+("mx_nrgrade.py","mx_nrtrade.py",DIR/"nrgrade/summary/done.json",DIR/"nrtrade/summary/done.json")
def weighted(k,d,t):
    parts,truth,flip,aux,live=targets(d,t)
    delta=changes(t)
    inc=np.where(delta>DRY,delta,0.)
    cost=np.ones_like(inc)
    share=PENALTY[k]
    label=np.arange(24)if k=="motor"else np.arange(24)//6
    rows=[]
    for subset,slots in (("screened",np.arange(1,K_DEPLOY)),("probes",np.arange(K_DEPLOY,len(NAMES)))):
        for group in np.unique(label):
            mask=np.isin(np.arange(len(NAMES)),slots)[None,None,:,None]&(label[None,None,None,:]==group)&(inc>0.)
            mag=inc[mask]
            if len(mag):
                top=np.quantile(mag,.975)
                clipped=np.minimum(mag,top)
                adj=(1.-share)+share*clipped/clipped.mean()
                assert abs(adj.mean()-1.)<1.e-8
                cost[mask]=adj
                rows.append(dict(subset=subset,group=int(group),n=len(mag),truncation=float(top),max_weight=float(adj.max())))
    truth[...,2]=((inc>0.)*cost).mean(1)
    return (parts,truth,flip,aux,live),rows
def fit_cost(k,s,out):
    setup(s);d=load_data("train");t=load_data("train",True)
    x,anchor=inputs(d,"parts");spec=normal(x)
    goal,scales=weighted(k,d,t)
    model=Components("parts")
    trace=optimize(model,(*apply_norm(x,spec),anchor,*goal),STEPS,10,s)
    torch.save(model.cpu().eval().state_dict(),out/"state.pt")
    save(out/"stats.npz",**spec);save(out/"curve.npz",loss=trace)
    result(dict(model=k,seed=s,updates=len(trace),alpha=PENALTY[k],scales=scales))
def load_cost(k,s):
    p=verify(DIR/"nrcost"/task(k,s));net=Components("parts")
    net.load_state_dict(torch.load(p/"state.pt",map_location="cpu",weights_only=True))
    return net.eval(),dict(np.load(p/"stats.npz"))
def forecast(d,k):
    x=inputs(d,"parts")
    if k=="lh":return prior(d)[...,2]
    group=[load_net(k,s)if k=="parts"else load_cost(k,s)for s in SEEDS]
    return np.stack([infer(d,*w,x)["prob"][...,2]for w in group]).mean(0)
def losses(alarm,truth,valid):
    decision=alarm[:,None]
    v,c=rates_nr(decision,truth,valid[:,None,:,None])
    severity=[];sums=[]
    for j in range(4):
        sl=slice(6*j,6*j+6);a=truth[...,sl]
        amount=np.where((a>DRY)&valid[:,None,:,None],a,0.)
        missed=np.where(decision[...,sl],0.,amount)
        severity.append(missed.sum()/amount.sum())
        sums.append((missed.sum(),amount.sum()))
    return np.r_[v,severity],c,np.array(sums)
MODELS=("lh","parts",*MODES)
def calibrate(out):
    setup(45100);d=load_data("cal");v=d["gain"]>0.;truth=changes(load_data("cal",True))
    data={k:forecast(d,k)for k in MODELS}
    base=losses(data["lh"]>.32,truth,v)[0]
    scales=np.arange(8,49)*.01
    results={};curves=[]
    for name in MODELS:
        q=np.stack([losses(data[name]>c,truth,v)[0]for c in scales])
        idx=np.argmin((q/base).max(1))
        results[name]=dict(cut=float(scales[idx]),worst=float((q[idx]/base).max()))
    # A fixed equal-compute comparison is primary. A six-model calibration with LH is exploratory.
    for key in ("parts","mild","heavy","motor"):
        for alpha in (.25,.50,.75):
            name=key+"_"+str(int(alpha*100))
            pred=alpha*data[key]+(1.-alpha)*data["lh"]
            q=np.stack([losses(pred>c,truth,v)[0]for c in scales])
            idx=np.argmin((q/base).max(1))
            results[name]=dict(cut=float(scales[idx]),worst=float((q[idx]/base).max()))
    primary=min(("mild","heavy","motor"),key=lambda k:results[k]["worst"])
    blend=min((k for k in results if "_"in k),key=lambda k:results[k]["worst"])
    for k,b in results.items():curves.append(dict(method=k,threshold=b["cut"],worst=b["worst"]))
    export(out/"frontier.csv",curves)
    result(dict(root=4050012,primary=primary,blend=blend,settings=results,reference=base.tolist()))
def plan():
    verify_graph("nrtrade",True)
    jobs={task(k,s):Task("mx_nrcost.py",("fit",k,s),files=COST_SRC,gpu=3100)for s in SEEDS for k in MODES}
    jobs["summary"]=Task("mx_nrcost.py",("calibrate",),tuple(jobs))
    return jobs
if __name__=="__main__":
    op=sys.argv[1];out=Path(os.environ["MX_OUT"])
    if op=="fit":fit_cost(sys.argv[2],int(sys.argv[3]),out)
    else:calibrate(out)
