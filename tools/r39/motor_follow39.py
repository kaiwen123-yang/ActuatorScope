"""Exploratory response to the observed R39R3 support failure. No new validation set."""
from base39 import *
import motor39 as prior
from motor39 import D, NAMES, SEEN, read_logs, switches, conditional, visible

METHODS=("shape","delay","normalized","norm_backoff","absolute","bounded",
         "backoff","half","lag_one","rbf","rbf_lag","rbf_current","rbf_velocity")


def update(train,query,n):
    wait,curve=prior.old.template((train["prev"],train["next"],train["truth"],train["history"]))
    grid=np.arange(1,21)
    reference=lambda t:t["prev"]+t["delta"]*curve[n:]
    delay=lambda t:np.where(grid[n:]<wait,t["prev"],t["next"])
    tr=visible(train,n)
    step,target=reference(query),train["truth"][:,n:]
    err=target-reference(tr)
    assert "truth"not in query and query["history"].shape[1]==12+n
    normalized=prior.prediction(train,query,n)[0]["all"]
    if n==0:
        out={k:step for k in METHODS}
        out.update(delay=delay(query),normalized=normalized)
        return out,np.zeros(len(step)),np.zeros(len(step))
    def change(v):
        return v["history"][:,12:]-v["history"][:,4:12].mean(1,keepdims=True)
    X,Y=change(tr),change(query)
    def normalize(a,b):
        s=a.std(0).clip(1.e-4)
        return (a-a.mean(0))/s,(b-a.mean(0))/s
    xt,xq=normalize(prior.normalized(tr),prior.normalized(query))
    support=np.max(abs(xq),axis=(1,2))
    gate=lambda z:1./(1.+np.maximum(0.,z-2.)**2)
    norm_backoff=step+gate(support)[:,None]*(normalized-step)
    # Regression around a prior, in the observed units rather than divided by a possibly small step.
    slope=np.einsum("n,ntc->tc",tr["delta"][:,0],X)/np.square(tr["delta"]).sum()
    left=X-tr["delta"][:,None]*slope
    right=Y-query["delta"][:,None]*slope
    x,q=normalize(left,right)
    z=np.max(abs(q),axis=(1,2))
    def prediction(a,b):
        if a.shape[1]==0:
            return step
        delta=conditional(a.reshape(len(a),-1),err,b.reshape(len(b),-1))
        return step+delta
    absolute=prediction(left,right)
    limit=np.max(abs(err),0)
    bounded=step+np.clip(absolute-step,-limit,limit)
    def kernel(x,q):
        if x.shape[1]==0:
            return step
        # Positive normalized weights, plus a unit prior on the no-revision action.
        distance=np.mean((x[:,None]-q[None,:])**2,axis=(-1,-2))
        weights=np.exp(-.5*distance)
        return step+(weights.T@err)/(1.+weights.sum(0)[:,None])
    lag=prediction(left[:,:-1],right[:,:-1])
    zlag=np.abs(q[:,:-1]).max((1,2))if n>1 else np.zeros_like(z)
    out=dict(shape=step,delay=delay(query),normalized=normalized,norm_backoff=norm_backoff,absolute=absolute,
        bounded=bounded,backoff=step+gate(z)[:,None]*(bounded-step),half=(step+bounded)*.5,
        lag_one=step+gate(zlag)[:,None]*np.clip(lag-step,-limit,limit),
        rbf=kernel(x,q),rbf_lag=kernel(x[:,:-1],q[:,:-1]),
        rbf_current=kernel(x[:,:,1:2],q[:,:,1:2]),rbf_velocity=kernel(x[:,:,2:],q[:,:,2:]))
    assert set(out)==set(METHODS)
    for k in ("bounded","backoff","half","lag_one","rbf","rbf_lag","rbf_current","rbf_velocity"):
        assert (np.abs(out[k]-step)<=limit+1.e-10).all()
    return out,support,z


def run():
    source=read_logs()
    folds=read(D/"motor_lock.json")["folds"]
    data={k:switches(a)for k,a in source.items()}
    hashes={}
    support=[]
    for row in folds:
        test=row["held"]
        train={k:np.concatenate([data[j][k]for j in row["train"]])for k in data[test]}
        frozen=load(D/row["file"])
        values={}
        for n in SEEN:
            v=visible(data[test],n)
            a,b,c=update(train,v,n)
            for k,label in [("normalized","all"),("shape","shape"),("delay","delay")]:
                np.testing.assert_array_equal(a[k],frozen[f"n{n}_{label}"])
            for k,y in a.items():
                values[f"{n}_{k}"]=y
            for i,(q,r)in enumerate(zip(b,c,strict=True)):
                support.append(dict(fold=row["fold"],held=test,event=i,seen=n,
                                    z_normalized=q,z_absolute=r))
        path=D/("guard_"+row["file"])
        save(path,**values)
        hashes[path.name]=sha(path)
    write(D/"motor_follow.json",dict(files=hashes,source=signed(__file__,prior.__file__),prior=sha(D/"motor_lock.json")))
    export(D/"motor_support.csv",support)
    results=[]
    for row in folds:
        name=row["held"]
        path=D/("guard_"+row["file"])
        assert sha(path)==hashes[path.name]
        predictions=load(path)
        for k,g in predictions.items():
            j,m=k.split("_",1)
            truth=data[name]["truth"][:,int(j):]
            err=g-truth
            results.append(dict(fold=row["fold"],held=name,events=len(err),seen=int(j),method=m,
                rmse_Nm=np.sqrt((err**2).mean()),mae_Nm=np.abs(err).mean(),
                peak_mae_Nm=abs(abs(g).max(1)-abs(truth).max(1)).mean(),
                worst_event_Nm=np.sqrt((err**2).mean(1)).max()))
    export(D/"motor_follow.csv",results)
    aggregated=[]
    for role in ("loo","trial5"):
        for n in SEEN:
            for m in METHODS:
                a=[r for r in results if r["fold"]==role and r["seen"]==n and r["method"]==m]
                assert len(a)==(4 if role=="loo"else 3)
                aggregated.append(dict(fold=role,seen=n,method=m,files=len(a),
                    rmse_Nm=np.mean([r["rmse_Nm"]for r in a]),
                    mae_Nm=np.mean([r["mae_Nm"]for r in a]),worst_Nm=max(r["rmse_Nm"]for r in a)))
    export(D/"motor_follow_summary.csv",aggregated)
    print(len(results),len(support),len(aggregated),flush=True)


if __name__=="__main__":
    run()
