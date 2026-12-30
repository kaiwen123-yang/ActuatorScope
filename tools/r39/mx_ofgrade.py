"""Cross-parent forecast audit with immutable calibration and unseen suffix scoring."""
from mx_ofrisk import *
from mx_nrtest import per_parent,aggregate,HEADS
from mx_nrtrade import rates_nr
SIG_G=RISK_SIG+("mx_ofrisk.py","mx_nrtest.py","mx_nrtrade.py",DIR/"ofrisk/summary/done.json")
def scores(tag):return dict(np.load(verify(DIR/"ofrisk"/str(tag))/"pred.npz"))
def readcut():return json.loads((verify(DIR/"ofrisk/summary")/"result.json").read_text())["thresholds"]
def task_grade(root,out):
    cuts=readcut();pred=scores(root);valid=pred["active"]
    y=changes(load_b(root,True));assert len(y)==72
    limit=np.array(json.loads((verify(DIR/"offit/summary")/"result.json").read_text())["cut"])
    storage={};principal=[];errors=[];front=[];motors=[]
    for k in CAND:
        p=pred[k];alarm=p>np.array(cuts[k])
        t=per_parent(alarm,y,valid);storage[k]=t
        mask=valid[:,None,:,None]
        if k!="physics":
            for v in np.arange(1,40)/40.:
                h,_=rates_nr(p[:,None]>v,y,mask)
                front.append(dict(root=root,method=k,cut=v,**dict(zip(HEADS[:4],h))))
        for label,ids in (("all",np.arange(72)),("unseen",np.flatnonzero(np.arange(72)%4>=2))):
            u=aggregate(t[ids]);a=t[ids].sum(0)
            principal.append(dict(root=root,method=k,group=label,n=len(ids),**dict(zip(HEADS,u)),
                          positives=int(a[0]),others=int(a[1]),missed=int(a[2]),alarms=int(a[3])))
            if "val_"+k not in pred:continue
            for j in range(4):
                sl=slice(j*6,6*j+6)
                z=y[ids,...,sl];v=pred["val_"+k][ids,None,:,sl]
                error=abs(z-v);length=limit[sl]
                for mag,m in (("all",np.ones_like(z,bool)),("tail",abs(z)>length),("rise",z>length),("fall",z< -length)):
                    g=valid[ids,None,:,None]&m
                    if not g.any():continue
                    lo=pred["range80"][ids,None,:,sl,0];hi=pred["range80"][ids,None,:,sl,2]
                    errors.append(dict(root=root,method=k,group=label,amount=mag,quantity=HEADS[j+4],
                        count=int(g.sum()),mae=error[g].mean(),median=np.median(error[g]),
                        sign=(np.sign(z)==np.sign(v))[g].mean(),coverage80=float(((z>=lo)&(z<=hi))[g].mean())if k=="joint"else""))
            if label=="all":
                # Paired tail errors per parent, pooling events only within a physical quantity.
                for j in range(4):
                    sl=slice(j*6,j*6+6);g=mask&(abs(y[...,sl])>limit[sl])
                    err=abs(y[...,sl]-pred["val_"+k][:,None,:,sl])
                    storage[f"{k}_{j}"]=np.stack(((g*err).sum((1,2,3)),g.sum((1,2,3))),-1)
        for j in range(24):
            v=y[...,j];up=(v>DRY)&valid[:,None];neg=(v<=DRY)&valid[:,None];big=(v>limit[j])&up;f=alarm[:,None,:,j]
            motors.append(dict(root=root,method=k,channel=j,positive=int(up.sum()),other=int(neg.sum()),
                miss=int((up&~f).sum()),alarm=int((neg&f).sum()),big=int(big.sum()),miss_big=int((big&~f).sum()),
                actual=np.where(up,v,0.).sum(),missed=np.where(up&~f,v,0.).sum()))
    save(out/"pairs.npz",**storage)
    for tag,q in (("rates",principal),("error",errors),("curve",front),("axes",motors)):export(out/(tag+".csv"),q)
    result(dict(seed=root,n=72))
def collect(out):
    import csv
    for name in ("rates","error","curve","axes"):
        rows=[]
        for r in ROOTS:
            with (dep(str(r))/(name+".csv")).open()as f:rows.extend(csv.DictReader(f))
        export(out/(name+".csv"),rows)
    data=[dict(np.load(dep(str(r))/"pairs.npz"))for r in ROOTS]
    d={k:np.concatenate([x[k]for x in data])for k in data[0]}
    rng=np.random.default_rng(46120);boot=20000
    specs=[(k,b)for k in ("joint","reserve")for b in ("lh","parts","blend","gru")]
    refs=["physics","parts","gru","direct"]
    def effects(ix):
        vals=[aggregate(d[k][ix])-aggregate(d[b][ix])for k,b in specs]
        ratio=lambda k,j:(lambda a:a[...,0]/a[...,1].clip(1))(d[k+"_"+str(j)][ix].sum(-2))
        for b in refs:vals.append(np.stack([ratio("joint",j)-ratio(b,j)for j in range(4)],-1))
        return np.concatenate(vals,-1)
    delta=effects(np.arange(144));values=[]
    for i in range(0,boot,250):
        values.append(effects(np.hstack((rng.integers(72,size=(250,72)),72+rng.integers(72,size=(250,72))))))
    idx=.025/len(delta)
    lo,hi=np.quantile(np.vstack(values),[idx,1-idx],0)
    fields=[(k,b,m)for k,b in specs for m in HEADS]+[("joint",b,"tail_mae_"+m)for b in refs for m in HEADS[4:]]
    export(out/"paired.csv",[dict(method=k,ref=b,measure=m,n=144,delta=x,lo=l,hi=h)for (k,b,m),x,l,h in zip(fields,delta,lo,hi)])
    cases=[];cuts=readcut()
    for c,(root,i)in enumerate(HIST):
        p=scores(f"m{c}");j=TRACK[c];k=FOCUS[c]
        with np.load(verify(DIR/"ofcases/summary")/f"c{c}.npz")as f:y=f["y"]
        v=y[...,k,j+16]-y[...,0,j+16]
        for m in CAND:
            for h in range(len(p[m])):
                cases.append(dict(root=root,parent=i,channel=j,model=m,init=h,n=v[:,h].size,
                    upper=int((v[:,h]>DRY).sum()),real_mean=v[:,h].mean(),score=p[m][h,k,j],cut=cuts[m][j],
                    alarm=int(p[m][h,k,j]>cuts[m][j]),median=p["val_"+m][h,k,j]if "val_"+m in p else"",
                    shift=p["switch"][h,k,j%12]if m=="joint"else""))
    export(out/"cases.csv",cases)
    result(dict(groups=ROOTS,n=144,contrasts=len(fields),seed=46120,bootstrap=boot))
def plan():
    verify_graph("ofrisk",True)
    jobs={str(r):Task("mx_ofgrade.py",(r,),files=SIG_G)for r in ROOTS}
    jobs["summary"]=Task("mx_ofgrade.py",("summary",),tuple(jobs),files=SIG_G)
    return jobs
if __name__=="__main__":
    out=Path(os.environ["MX_OUT"])
    if sys.argv[1]=="summary":collect(out)
    else:task_grade(int(sys.argv[1]),out)
