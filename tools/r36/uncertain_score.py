"""E20B. Strict, budget-matched and fixed-threshold decisions. No outcomes passed into selection."""
from common import *
import uncertain_bank as ub, uncertain_data as ud
from concurrent.futures import ProcessPoolExecutor
from itertools import product
RATES=(.005,.01,.02,.05,.10)
LABELS=["rate","cost_gain","regret","any_cost_harm","any_I_harm","any_shaft_harm","any_peak_harm",
        "either_above_0p01","mean_I_positive","mean_shaft_positive","worst_I","worst_shaft","worst_cost","delta_rad"]

def rank(x,old,small):
    # delta columns are candidate minus the common blind action.
    ix=np.arange(len(x))
    allowed=np.ones((len(x),17),bool)
    if small:allowed[:,1:8]=False;allowed[:,9:16]=False
    allowed[ix,old]=False
    allowed_score=-.5*(x[:,:,0]+x[:,:,3])-2*np.maximum(x[:,:,4:6],0).sum(2)
    score=np.where(allowed,allowed_score,-np.inf)
    best=np.argmax(score,1)
    robust=np.where(allowed&np.all(x[:,:,4:6]<=0,axis=2),-x[:,:,3],-np.inf)
    winner=robust.argmax(1)
    strict=np.where(robust[ix,winner]>1e-10,winner,old)
    return best,score[ix,best],strict

def act(old,choice,score,limit,matched=False):
    if matched:
        # Diagnostic top-k, disjoint from thresholded policies.
        order=np.argsort(-score,kind="stable")
        keep=order[:round(len(old)*limit)]
        out=old.copy();out[keep]=choice[keep]
        check(np.sum(out!=old)==len(keep),"budget")
        return out
    return np.where(score>=limit,choice,old)

def metrics(truth,pick,old):
    ix=np.arange(len(old))
    chosen=truth[ix,:,pick,:]
    diff=chosen-truth[ix,:,old,:]
    peak=diff.max(1)
    harm=peak>1e-8
    best=truth[...,0].min(2)
    pos=peak.clip(min=0)
    return np.column_stack([pick!=old,-diff[:,:,0].mean(1),(chosen[:,:,0]-best).mean(1),harm,
              harm[:,1:].any(1),(peak[:,1:]>.01).any(1),pos[:,1:],pos[:,1:],pos[:,0],np.abs(ud.ACTIONS[pick]-ud.ACTIONS[old])])

def read(tag,s,signature):
    f=ub.ROOT/f"{tag}_{s}.npz"
    with np.load(f) as z:
        check(np.array_equal(z["sig"],signature),"bank")
        return {k:z[k] for k in z.files if k!="sig"}

def scores(job):
    tag,s=job
    sig=ub.signature()
    dst=ub.ROOT/f"policies_{tag}_{s}.npz"
    threshold=read("threshold",s,sig)
    data=read(tag,s,sig)
    old=data["old"]
    truth=ud.load(tag)["truth"]
    check(truth.shape==(8192,12,17,3),"truth")
    values={};picks={}
    def store(key,choice):
        values[key]=metrics(truth,choice,old)
        picks[key]=choice.astype(np.int8)
    store("baseline",old)
    for model,small in product(ub.OPTIONS,(False,True)):
        if small and model=="blind":continue
        prefix=model+("_3" if small else "_17")
        best,score,strict=rank(data[model],old,small)
        _,q,_=rank(threshold[model],threshold["old"],small)
        store(prefix+"_strict",strict)
        store(prefix+"_positive",act(old,best,score,1e-10))
        for rate in RATES:
            label=str(int(rate*1000))
            store(prefix+"_match"+label,act(old,best,score,rate,True))
            if rate in (.02,.05,.10):
                limit=np.sort(q)[-round(len(q)*rate)]
                store(prefix+"_threshold"+label,act(old,best,score,limit))
    fields=sorted(values)
    save(dst,sig=sig,names=np.array(fields),picks=np.stack([picks[k] for k in fields]),x=np.stack([values[k] for k in fields]))
    print("scored",tag,s,len(fields),flush=True)

def summary(x,picks,old):
    z=x.mean(0);p=z.mean(0)
    p[10:13]=x[:,:,10:13].max((0,1))
    return dict(stats=p.tolist(),tail5_regret=float(np.sort(z[:,2])[-410:].mean()),by_seed_rate=x[:,:,0].mean(1).tolist(),
           changed=int((picks!=old).sum()),union=int(x[:,:,6].any(0).sum()))

def interval(delta):
    rng=np.random.default_rng(367020)
    # paired resampling, averaging seeds within the parent
    v=delta.mean(0)[:,[1,6,7]]
    stats=np.vstack([v[rng.integers(len(v),size=(32,len(v)))].mean(1) for _ in range(64)])
    return dict(change=v.mean(0).tolist(),ci=np.quantile(stats,[.025,.975],axis=0).tolist())

def run():
    verify()
    sig=ub.signature()
    with ProcessPoolExecutor(6) as pool:
        list(pool.map(scores,product(("eval","shift"),SEEDS)))
    result={}
    for tag in ("eval","shift"):
        files=[np.load(ub.ROOT/f"policies_{tag}_{s}.npz") for s in SEEDS]
        names=files[0]["names"].tolist()
        check(all(a["names"].tolist()==names for a in files),"names")
        cells=np.stack([a["x"] for a in files]);ids=np.stack([a["picks"] for a in files])
        check(np.isfinite(cells).all(),"finite")
        tab={k:summary(cells[:,i],ids[:,i],ids[:,names.index("baseline")]) for i,k in enumerate(names)}
        pairs={}
        for k in ("match20","match50","match100","strict"):
            for base in ("duration_17","point_17","blind_17"):
                for model in ("joint_17","scaled_17") if tag=="shift" else ("joint_17",):
                    a,b=model+"_"+k,base+"_"+k
                    pairs[a+"_minus_"+b]=interval(cells[:,names.index(a)]-cells[:,names.index(b)])
        result[tag]=dict(table=tab,pairs=pairs)
    case=[]
    for s in SEEDS:
        f=read("case",s,sig)
        row={}
        for k in ub.OPTIONS:
            row[k]=dict(hold_delta=f[k][0,8].tolist(),strict3=int(rank(f[k],f["old"],True)[2][0]),
                       strict17=int(rank(f[k],f["old"],False)[2][0]))
        case.append(row)
    report("e20b",results=result,case6518=case,parents=8192,seeds=SEEDS,columns=LABELS,
           paired_columns=["gain","any_peak_harm","either_above_0p01"])
if __name__=="__main__":run()
