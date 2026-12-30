"""Repeat 83% calibration and score magnitude without changing that operating point."""
from mx_ofroute import *
RSIG=FROZEN+("mx_ofroute.py",DIR/"ofroute/summary/done.json")
def close(out):
    cuts=json.loads((verify(DIR/"ofcompare/summary")/"result.json").read_text())["cuts"]
    scale=np.asarray(json.loads((verify(DIR/"offit/summary")/"result.json").read_text())["cut"])
    votes=("budget","drive","lh","blend");prior=("physics","drive","recurrent")
    store={k:[]for k in votes};rows=[];size=[];cases=[];events=[]
    for k,r in LOCK.items():
        y=changes(load_future(k,True))
        pred=dict(np.load(verify(DIR/"ofhold"/k)/"pred.npz"))
        delta=dict(np.load(verify(DIR/"ofroute"/k)/"values.npz"))
        valid=pred["valid"];mask=valid[:,None,:,None]
        for m in votes:
            alarm=pred["drive"if m=="budget"else m]>np.array(cuts[m])
            t=per_parent(alarm,y,valid);store[m].append(t)
            for group,ix in (("all",np.arange(72)),("unseen",np.flatnonzero(np.arange(72)%4>=2))):
                s=t[ix].sum(0);z=aggregate(t[ix])
                big=(y[ix]>scale)&mask[ix]
                rows.append(dict(root=r,model=m,group=group,n=len(ix),**dict(zip(HEADS,z)),up=int(s[0]),
                    other=int(s[1]),miss=int(s[2]),alarm=int(s[3]),big=int(big.sum()),miss_big=int((big&~alarm[ix,None]).sum())))
        for j in range(4):
            sl=slice(6*j,6*j+6);v=y[...,sl];g=scale[sl]
            for tag,large in (("tail",abs(v)>g),("rise",v>g),("fall",v< -g),("all",np.ones_like(v,bool))):
                ok=mask&large;values=[]
                for key in (*prior,*MIX):
                    z=delta[key][:,None,:,sl];err=abs(z-v)
                    values.append((err*ok).sum((1,2,3)))
                    size.append(dict(root=r,model=key,channel=HEADS[4+j],subset=tag,n=int(ok.sum()),
                         mae=float(err[ok].mean()),mean_signed_error=float((z-v)[ok].mean()),
                         wrong=int((ok&(np.sign(z)!=np.sign(v))).sum())))
                if tag=="tail":store.setdefault(str(j),[]).append(np.stack([*values,ok.sum((1,2,3))],-1))
    for c,(root,i)in enumerate(HIST):
        q=dict(np.load(verify(DIR/"ofroute"/f"m{c}")/"values.npz"))
        y=np.load(verify(DIR/"ofcases/summary")/f"c{c}.npz")["y"]
        j=TRACK[c];k=FOCUS[c]
        for h,weight in enumerate(q["weights"][:,k,j]):
            v=y[:,h,:,k,j+16]-y[:,h,:,0,j+16]
            cases.append(dict(root=root,parent=i,channel=j,init=h,observed=v.mean(),n=v.size,
                nominal=weight[0],weak=weight[1],strong=weight[2],**{m:q[m][h,k,j]for m in (*prior,*MIX)}))
    data={k:np.concatenate(v)for k,v in store.items()}
    block=[(m,q)for m in ("lh","blend","drive")for q in HEADS]
    block+=[(m,"tail_mae_"+q)for m in (*prior,"uniform","single","memory","free")for q in HEADS[4:]]
    def stats(ix):
        a=aggregate(data["budget"][ix])
        vals=[a-aggregate(data[m][ix])for m in ("lh","blend","drive")]
        amounts=np.stack([data[str(j)][ix].sum(-2)for j in range(4)],-2)
        for j in (0,1,2,4,5,6,7):
            vals.append((amounts[...,3]-amounts[...,j])/amounts[...,-1].clip(1))
        return np.concatenate(vals,-1)
    base=stats(np.arange(144))
    rng=np.random.default_rng(46377)
    draws=np.vstack([stats(np.hstack((rng.integers(72,size=(250,72)),72+rng.integers(72,size=(250,72)))))for h in range(80)])
    lo,hi=np.quantile(draws,[.025/len(block),1-.025/len(block)],axis=0)
    for j,(m,name)in enumerate(block):
        events.append(dict(method="route"if name.startswith("tail")else"budget",ref=m,metric=name,delta=base[j],lo=lo[j],hi=hi[j]))
    for name,v in (("rates",rows),("amounts",size),("cases",cases),("effects",events)):export(out/(name+".csv"),v)
    result(dict(roots=LOCK,systems=144,repeats=20000,rng=46377,ncontrasts=len(block),primary="budget"))
def plan():
    verify_graph("ofroute",True)
    return dict(summary=Task("mx_ofrep.py",(),files=RSIG))
if __name__=="__main__":close(Path(os.environ["MX_OUT"]))
