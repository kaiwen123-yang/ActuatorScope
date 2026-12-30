"""Audit cross-driver forecasts on new development systems and on the three archived histories."""
from mx_ofcompare import *
J_SIG=WCMP+("mx_ofcompare.py",DIR/"ofcompare/summary/done.json")
def pred_w(k):return dict(np.load(verify(DIR/"ofcompare"/k)/"pred.npz"))
def assess(out):
    cuts=json.loads((verify(DIR/"ofcompare/summary")/"result.json").read_text())["cuts"]
    size=np.array(json.loads((verify(DIR/"offit/summary")/"result.json").read_text())["cut"])
    rate=[];err=[];cases=[];rows=[];stored={k:[]for k in AMB}
    for part in ("check1","check2"):
        root=SETS[part][0];pred=pred_w(part);valid=pred["valid"];y=changes(read_w(part,True))
        worlds=pred["worlds"]
        conflict=(worlds.min(2)< -DRY)&(worlds.max(2)>DRY)
        total=valid[:,None,:,None]
        for k in AMB:
            alarm=pred[k]>np.array(cuts[k]);count=per_parent(alarm,y,valid)
            stored[k].append(count)
            for group,ix in (("all",np.arange(72)),("unseen",np.flatnonzero(np.arange(72)%4>=2))):
                a=aggregate(count[ix]);s=count[ix].sum(0)
                rate.append(dict(root=root,model=k,group=group,n=len(ix),**dict(zip(HEADS,a)),
                    up=int(s[0]),other=int(s[1]),miss=int(s[2]),alarm=int(s[3])))
            for name,flag in (("opposite",conflict),("other",~conflict)):
                mask=total&flag[:,None]
                up=(y>DRY)&mask;neg=(y<=DRY)&mask;big=(y>size)&mask
                rows.append(dict(root=root,model=k,group=name,count=int(mask.sum())*3,up=int(up.sum()),miss=int((up&~alarm[:,None]).sum()),
                         other=int(neg.sum()),alarms=int((neg&alarm[:,None]).sum()),big=int(big.sum()),miss_big=int((big&~alarm[:,None]).sum())))
        for k in ("joint",*WNET,"physics"):
            z=pred["val_"+k]if k!="physics"else pred[k]
            for j in range(4):
                sl=slice(6*j,6*j+6)
                delta=y[...,sl];v=z[:,None,:,sl]
                for name,idx in (("all",np.ones_like(delta,bool)),("tail",abs(delta)>size[sl]),("rise",delta>size[sl]),("fall",delta< -size[sl])):
                    mask=idx&total;error=abs(v-delta)
                    err.append(dict(root=root,model=k,subset=name,quantity=HEADS[4+j],n=int(mask.sum()),
                        mae=error[mask].mean(),wrong=int(((np.sign(v)!=np.sign(delta))&mask).sum())))
    for c,(root,i)in enumerate(HIST):
        pred=pred_w("m"+str(c));j=TRACK[c];k=FOCUS[c]
        y=np.load(verify(DIR/"ofcases/summary")/f"c{c}.npz")["y"]
        v=y[...,k,j+16]-y[...,0,j+16]
        for key in ("joint",*WNET):
            for h in range(len(pred[key])):
                worlds=pred["worlds"][h,k,:,j]
                cases.append(dict(root=root,parent=i,channel=j,init=h,model=key,n=v[:,h].size,up=int((v[:,h]>DRY).sum()),
                    mean=v[:,h].mean(),median=pred["val_"+key][h,k,j],arrival=pred[key][h,k,j],
                    alarm=int(pred[key][h,k,j]>cuts[key][j]),neutral=worlds[0],weaker=worlds[1],stronger=worlds[2]))
    metrics={k:np.concatenate(v)for k,v in stored.items()};comparisons=["lh","joint","blend","repeat","recurrent"]
    rng=np.random.default_rng(46251);runs=20000
    def contrast(ix):
        v=aggregate(metrics["drive"][ix])
        return np.stack([v-aggregate(metrics[k][ix])for k in comparisons],-2)
    delta=contrast(np.arange(144))
    v=np.vstack([contrast(np.hstack((rng.integers(72,size=(250,72)),72+rng.integers(72,size=(250,72)))))for h in range(runs//250)])
    l,u=np.quantile(v,[.025/40,1.-.025/40],0)
    pair=[dict(ref=k,quantity=q,n=144,delta=delta[i,j],lo=l[i,j],hi=u[i,j])for i,k in enumerate(comparisons)for j,q in enumerate(HEADS)]
    for name,tab in (("rates",rate),("error",err),("cases",cases),("conflict",rows),("paired",pair)):export(out/(name+".csv"),tab)
    result(dict(groups=[4060021,4060022],parents=144,contrasts=40,repeats=runs,rng=46251))
def plan():
    verify_graph("ofcompare",True)
    return dict(summary=Task("mx_ofjudge.py",(),files=J_SIG))
if __name__=="__main__":assess(Path(os.environ["MX_OUT"]))
