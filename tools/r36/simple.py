"""D12. Per-family H cut-time baselines. No pretraining, no future setpoints or feedback."""
from common import *
from concurrent.futures import ProcessPoolExecutor
from evidence import CI
import roll, torch
from scipy.linalg import solve

def groups():
    tr=np.load(DATA/"families_train.npz")["family"]
    va=np.load(DATA/"families_validation.npz")["family"]
    check(np.all(np.bincount(tr)==8) and np.all(np.bincount(va)==1),"folds")
    fold=np.empty(len(tr),int)
    for n in range(12):
        fold[np.where(tr==n)[0]]=np.arange(8)%4
    return tr,va,fold

def load(part):
    with np.load(DATA/("H_"+part+".npz")) as a:
        x,u,y,rec=[a[k] for k in ("x","u","y","rec")]
    starts=[]
    offset=0
    for f in sorted((DATA/"h/dev108"/part).glob("*/command.npz")):
        with np.load(f) as a:
            ids=windows(a["t_ns"]*1e-9,a["q_rad"],a["current_A_sdk"],a["goal_rad"],
                      a["valid"],a["segment"],.075,a["submitted_ns"]*1e-9,.05)[3]
        k=0
        while k+16<=len(ids):
            if ids[k+15]-ids[k]==15:
                starts.append(k+offset)
                k+=16
            else:k+=1
        offset+=len(ids)
    ix=np.array(starts)
    idx=ix[:,None]+np.arange(16)
    check(np.all(rec[idx]==rec[ix,None]) and offset==len(rec),"blocks")
    if part=="validation":np.testing.assert_array_equal(idx,roll.select())
    return x[ix].astype(float),u[ix,:,1].astype(float),np.abs(u[idx,: ,2]+y[idx,:,1]).max(1).astype(float),rec[ix]

def make(x,u):
    dq,e,du,i,di=[x[:,:,:,k] for k in range(5)]
    I=np.abs(i)
    cx=np.concatenate([I,np.abs(di),np.stack([I.mean(2),I.max(2),I.std(2),I.min(2),
                    np.sqrt((i**2).mean(2)),np.abs(i.mean(2)),I[:,:,-1]-I[:,:,0]],2)],2)
    motion=np.concatenate([np.abs(dq),np.abs(e),np.abs(du),np.abs(u[:,:,None])],2)
    pair=np.concatenate([i*e,i*dq,di*du,di*e,di*dq],2)
    return dict(last=I[:,:,-1:],history=cx,motion=motion,products=pair,
                combined=np.concatenate([cx,motion,pair],2))

def scale(X,mask):
    z=X[mask]
    return (X-z.mean(0))/z.std(0,ddof=1).clip(min=1e-6)

def ridge(x,y,mask,penalty):
    a=x[mask]
    b=y[mask]
    mu=b.mean(0)
    g=a.T@a
    g.flat[::len(g)+1]+=len(a)*penalty
    return x@solve(g,a.T@(b-mu),assume_a="pos")+mu

def metrics(p,y):
    p=p.clip(min=0)
    keep=[0,1,3,4,5]
    a=np.abs(p-y)
    v=y.max(1)-p.max(1)
    return np.r_[a.mean(),np.abs(v).mean(),np.abs(y[:,keep].max(1)-p[:,keep].max(1)).mean(),
                   v.clip(min=0).mean(),a.mean(0)]*1000

def fit(group):
    tr,va,fold=groups()
    train=load("train")
    val=load("validation")
    use=tr[train[3]]!=group
    hold=va[val[3]]==group
    x,u,y,ids=[np.concatenate([a[use],b[hold]]) for a,b in zip(train,val)]
    ok=np.arange(len(y))<use.sum()
    check(len(np.unique(ids[ok]))==88 and np.all(tr[ids[ok]]!=group),"group exclusion")
    X=np.column_stack([x.reshape(len(y),-1),u])
    base=ridge(scale(X,ok),y,ok,.01)
    cv=base.copy()
    for f in range(4):
        held=ok&(fold[ids]==f)
        use=ok&~held
        check(len(np.unique(ids[use]))==66 and not np.intersect1d(ids[use],ids[held]).size,"nested")
        cv[held]=ridge(scale(X,use),y,use,.01)[held]
    out={}
    def assess(k,p):
        out[k]=metrics(p[~ok],y[~ok])
    assess("raw",base)
    assess("hold",np.abs(x[:,:,-1,3]))
    for k,Xj in make(x,u).items():
        z=np.clip(scale(Xj,ok),-4,4)
        for name,target,b in [("direct",y,0),("local",y-base,base),("oof",y-cv,base)]:
            pred=b+np.column_stack([ridge(z[:,j],target[:,j],ok,.1) for j in range(6)])
            assess(name+"_"+k,pred)
    return out

def main():
    verify()
    torch.set_num_threads(1)
    with ProcessPoolExecutor(int(os.environ.get("AS_WORKERS",12))) as pool:
        rows=list(pool.map(fit,range(12)))
    data={k:np.stack([v[k] for v in rows]) for k in rows[0]}
    conf={k:d.mean(0).tolist() for k,d in data.items()}
    check(all(v.shape==(12,10) and np.isfinite(v).all() for v in data.values()),"scores")
    d10=[np.load(RUN/"dr/d10"/f"{s}.npz") for s in SEEDS]
    def get(k):
        return np.stack([a[k] for a in d10])[...,:3]
    np.testing.assert_allclose(data["raw"][:,:3],get("raw")[0],atol=.02)
    pairs={}
    for a in ("local_history","oof_history","local_combined","oof_combined","direct_history","direct_combined"):
        for k in ("signed_T6_local","plain_T6_local","plain_random_local","signed_random_local","raw"):
            pairs[a+"_over_"+k]=CI(get(k)-data[a][None,:,:3])
    for a,b in (("local_history","local_last"),("local_combined","local_history"),
                ("oof_history","local_history"),("oof_combined","oof_history"),("direct_combined","direct_history"),("direct_history","hold")):
        pairs[a+"_over_"+b]=CI((data[b]-data[a])[None,:,:3])
    report("d12",folds=12,blocks=367,means=conf,pairs=pairs,
           units=["axis_mA","peak_mA","without_J3_mA","under_mA"]+["J"+str(j)+"_mA" for j in range(1,7)],
           by_family={k:v[:,1].tolist() for k,v in data.items()})
if __name__=="__main__":main()
