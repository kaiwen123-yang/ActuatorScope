"""Report policy value, not the most favorable predicted tension. Paired resampling by complete robot."""
from common import *
import control26 as p, tether26 as w
from itertools import product

NAMES=("geom","nominal","ls","irls","gn3","plain","random","B","oracle")
MARGINS=(.02,.0,.05)
EXTRA=["effective_N","success","abstain","selected_N","predicted_N","level_capped","menu_loss_N","true_choice"]
def decision(a,m,method,seed,guard):
    if method=="geom":
        score=np.where(a["geom"][m],a["levels"][None,:],-np.inf)
        pos=score.argmax()
        pick=-1 if not np.isfinite(score.max()) else int(9*m[pos//9]+pos%9)
        pred=0. if pick<0 else a["levels"][pick%9]
    else:
        name=method+"_"+str(seed) if method in ("plain","random","B") else method
        z=a["actual" if name=="oracle" else name]
        pick=p.select(z,m,0 if method=="oracle" else guard)
        pred=0. if pick<0 else z.reshape(-1,17)[pick,0]
    return pick,pred

def row(a,m,method,seed,guard):
    pick,pred=decision(a,m,method,seed,guard)
    y=a["actual"];u=y[m]
    best=np.where(w.feasible(u),u[:,:,0],0.).max()
    measured=y.reshape(-1,17)[pick] if pick>=0 else np.zeros(17)
    ok=bool(pick>=0 and w.feasible(measured))
    actual=measured[0] if ok else 0.
    check(actual<=best+1.e-7,"oracle")
    return np.r_[actual,ok,pick<0,measured[0],pred,ok and (pick%9==8),best-actual,pick,measured]

def read_all(view):
    identity=np.array([*p.sig(),sha(p.ROOT/f"est_{view}.npz")])
    result=[]
    for i in range(p.N):
        with p.read(view,i) as a:
            check(np.array_equal(a["sig"],identity),"grid signature")
            loaded={k:a[k] for k in a.files if k!="sig"}
        check(loaded["actual"].shape==(9,9,len(w.COLUMNS)) and loaded["mass"]==p.s.a.LOADS[i%2],"pair")
        result.append(loaded)
    return result

def compare(x,y):
    v=x-y
    paired=v.mean(0)
    n=len(paired)
    rng=np.random.default_rng(368088)
    draws=rng.integers(n,size=(10000,n))
    d=paired[draws,0].mean(1)
    base=y[:,:,0].mean()
    return dict(gain_N=float(paired[:,0].mean()),ci_N=np.quantile(d,[.025,.975]).tolist(),
         fraction=float(paired[:,0].mean()/base) if base else None,
         success_gain=float(paired[:,1].mean()),by_seed_N=v[:,:,0].mean(1).tolist(),
         wins=int((paired[:,0]>1e-6).sum()),losses=int((paired[:,0]<-1e-6).sum()),
         changed_choice=int((abs(v[:,:,7])>.1).any(0).sum()),
         passed_both_gain_N=float(np.where((x[:,:,1]>0)&(y[:,:,1]>0),v[:,:,0],0).mean()),
         pass_flip_gain_N=float(np.where(x[:,:,1]!=y[:,:,1],v[:,:,0],0).mean()))

def summarize(x):
    check(np.isfinite(x).all(),"finite")
    keys=("effective_N","success","abstain","selected_N","predicted_N","level_capped","menu_loss_N")
    info=dict(zip(keys,x.mean((0,1))[:7].tolist()))
    passed=x[:,:,1]>0
    realized=x[passed][:,8:]
    info.update(seed_N=x[:,:,0].mean(1).tolist(),fail_counts=(~passed).sum(1).tolist(),
            passed_metrics=realized.mean(0).tolist() if len(realized) else None,
            limited_by_axis=np.bincount(realized[:,-1].astype(int),minlength=6).tolist(),
            failure_parents=np.where((~passed).any(0))[0].tolist())
    return info

def collect(view,data):
    result={}
    for margin in MARGINS:
        table={};samples={}
        for key,menu in p.MENUS.items():
            for model in NAMES:
                name=key+"_"+model
                seeds=SEEDS if model in ("plain","B","random") else SEEDS[:1]
                x=np.array([[row(a,menu,model,s,margin) for a in data] for s in seeds])
                if len(x)==1:x=x.repeat(len(SEEDS),0)
                samples[name]=x
                table[name]=summarize(x)
        pairs={}
        for model in NAMES:
            for ref in ("line","fixed"):
                pairs[model+"_over_"+ref]=compare(samples["team_"+model],samples[ref+"_"+model])
        for model in NAMES:
            if model!="B":
                pairs["B_over_"+model]=compare(samples["team_B"],samples["team_"+model])
        for ref in ("plain","gn3","nominal"):
            delta=samples["team_B"]-samples["line_B"]-samples["team_"+ref]+samples["line_"+ref]
            rng=np.random.default_rng(368088)
            vals=delta[:,:,0].mean(0)
            pairs["interaction_"+ref]=dict(mean_N=vals.mean(),ci_N=np.quantile(vals[rng.integers(len(vals),size=(10000,len(vals)))].mean(1),[.025,.975]).tolist())
        result[str(margin)]=dict(table=table,pairs=pairs)
        save(p.ROOT/f"scores_{view}_{margin}.npz",**samples,sig=p.sig())
    return result

def main():
    verify()
    groups={}
    for view in p.ROOTS:
        a=read_all(view)
        groups[view]=collect(view,a)
        print(view,[(k,round(v["effective_N"],4)) for k,v in groups[view]["0.02"]["table"].items() if k.startswith("team_")],flush=True)
    report("e26d",parents_per_group=p.N,groups=groups,roots=p.ROOTS,levels=w.LEVELS.tolist(),
           metrics=w.COLUMNS,seed_ids=SEEDS,hold_s=2.,main_margin=.02)

if __name__=="__main__":main()
