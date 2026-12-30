"""Freeze a micro+macro operating rule on calibration only. Analyse distribution shift across parents."""
from nr_select import *
from mx_nrjoint import labels,batch
from scipy.stats import t as student
RANGE=("lh","parts","direct","cause","mixed")
def infer_all(d,j):
    x=inputs(d,"parts")
    old=risk(signals(d),*load_rise("aware",44101+j))[0][...,2]
    p=infer(d,*load_net("parts",SEEDS[j]),x)["prob"][...,2]
    q=causal_infer(d,*load_cause("cause",SEEDS[j]),x)["rise"]
    u=infer(d,*load_net("direct",SEEDS[j]),x)["prob"][...,2]
    return dict(lh=old,parts=p,direct=u,cause=q,mixed=(p+q+old)/3.)
def rates_nr(pred,truth,active):
    pos=truth>DRY
    shape=(len(pred),-1)
    flatten=lambda v:v.reshape(*shape).sum(1)
    up=pos&active
    neg=~pos&active
    a,b=flatten(up),flatten(neg)
    fn=flatten(up&~pred);fp=flatten(neg&pred)
    x=(a>0)&(b>0)
    return np.array([(fn[x]/a[x]).mean(),(fp[x]/b[x]).mean(),fn.sum()/a.sum(),fp.sum()/b.sum()]),np.stack((a,b,fn,fp),1)
def cut(out):
    setup(45100);d=load_data("cal");y=changes(load_data("cal",True));mask=d["gain"][:,None,:,None]>0
    ensemble=pack([infer_all(d,j)for j in range(3)])
    targets=rates_nr(ensemble["lh"].mean(0)[:,None]>.32,y,mask)[0];cuts={}
    grid=np.arange(1,199)*.005
    rows=[]
    for k in RANGE:
        p=ensemble[k].mean(0)[:,None]
        vals=np.stack([rates_nr(p>c,y,mask)[0]for c in grid])
        idx=np.argmin((vals/targets).max(1))
        cuts[k]=float(grid[idx])
        rows.append(dict(method=k,threshold=cuts[k],parent_miss=vals[idx,0],parent_alarm=vals[idx,1],
            pooled_miss=vals[idx,2],pooled_alarm=vals[idx,3],worst_ratio=(vals[idx]/targets).max()))
    export(out/"thresholds.csv",rows)
    result(dict(root=4050012,thresholds=cuts,baseline=targets.tolist()))
def forecast(root,out):
    setup(45100)
    x=pack([infer_all(batch(root,j,0),j)for j in range(3)])
    valid=np.stack([batch(root,j,0)["gain"]>0 for j in range(3)])
    save(out/"pred.npz",**x,valid=valid)
    result(dict(root=root))
def grade_trade(out):
    setup(45100)
    rules=json.loads((dep("threshold")/"result.json").read_text())["thresholds"];scores=[];axes=[];tests=[];pairs=[]
    for root in (4050013,*TEST):
        if root==4050013:
            d=load_data("dev");t=changes(load_data("dev",True));active=d["gain"][:,None,:,None]>0.
            allp=pack([infer_all(d,j)for j in range(3)])
            p={k:h.mean(0)[:,None]for k,h in allp.items()}
        else:
            y=labels(root)["y"][:,:,:,:,0]
            t=y[...,16:40]-y[...,:1,16:40]
            d=dict(np.load(dep(str(root))/"pred.npz"))
            active=d.pop("valid").transpose(1,0,2)[:,:,None,None,:,None]
            p={k:h.transpose(1,0,2,3)[:,:,None,None]for k,h in d.items()}
        for panel,ix in (("all",np.arange(N)),("held",np.flatnonzero(np.arange(N)%4>=2))):
            metrics={}
            for k in RANGE:
                thresholds={"four":rules[k],"frozen":dict(lh=.32,parts=.32,direct=.315,cause=.285,mixed=rules[k])[k]}
                for rule,c in thresholds.items():
                    pred=p[k][ix]>c;mask=active[ix];z=t[ix]
                    v,q=rates_nr(pred,z,mask);a,b,fn,fp=q.sum(0)
                    scores.append(dict(root=root,group=panel,method=k,rule=rule,n=len(z),cut=c,positive=int(a),negative=int(b),
                                missed=int(fn),false_count=int(fp),parent_miss=v[0],parent_alarm=v[1],pooled_miss=v[2],pooled_alarm=v[3]))
                    metrics[k,rule]=q
                    if rule=="four"and panel=="all":
                        for j in range(24):
                            v0,r0=rates_nr(pred[...,j:j+1],z[...,j:j+1],mask)
                            a0,b0,c0,d0=r0.sum(0)
                            axes.append(dict(root=root,method=k,quantity=("rms_A","rms_Nm","peak_A","peak_Nm")[j//6],axis=1+j%6,
                                          positive=a0,negative=b0,miss=c0,false_count=d0))
            for k in ("parts","cause","mixed"):
                a=metrics[k,"four"];b=metrics["lh","frozen"]
                for j,label in enumerate(("miss","alarm")):
                    mask=a[:,j]>0
                    val=(a[mask,j+2]-b[mask,j+2])/a[mask,j]
                    tests.append((dict(root=root,group=panel,method=k,metric=label),val))
    for row,v in tests:
        h=student.ppf(1.-.025/len(tests),len(v)-1)*v.std(ddof=1)/np.sqrt(len(v))
        pairs.append(dict(**row,n=len(v),delta=v.mean(),lo=v.mean()-h,hi=v.mean()+h))
    for k,r in (("comparison",scores),("channels",axes),("pairs",pairs)):export(out/(k+".csv"),r)
    result(dict(roots=[4050013,*TEST],tests=len(tests),methods=RANGE))
def plan():
    for g in ("nrcause","nrtrial"):verify_graph(g,True)
    f=SELECT_FILES+("mx_nrjoint.py",DIR/"nrtrial/summary/done.json")
    jobs={"threshold":Task("mx_nrtrade.py",("threshold",),files=f)}
    for r in TEST:jobs[str(r)]=Task("mx_nrtrade.py",(r,),("threshold",))
    jobs["summary"]=Task("mx_nrtrade.py",("summary",),tuple(jobs))
    return jobs
if __name__=="__main__":
    op=sys.argv[1];out=Path(os.environ["MX_OUT"])
    if op=="threshold":cut(out)
    elif op=="summary":grade_trade(out)
    else:forecast(int(op),out)
