"""Count preparation, identification, task and recovery on the paired MX ambiguity test.
A common reader estimates stiffness in the unknown-k test. Only the preload readout is masked.
"""
from mx_zlpreload import (NAMES,ROOTS,KS,LOADS,prepare,object_trial,noise,follow,metrics,
           BASE_FILES,FIELDS,algebra,WAVES,blocks)
from mx_flow import DIR,verify,result,Task,dep
from qx_stats import receipt,export
import os,sys,numpy as np,json
from pathlib import Path
F=BASE_FILES+("mx_zlpreload.py","mx_contactid.py","mx_offset.py","qx_stats.py")
def all_arms(split):
    if split=="tune":return NAMES
    info=json.loads((dep("select")/"result.json").read_text())
    return tuple(dict.fromkeys(("natural","positive","small","large",info["selected"])))
def measure(split,i,options,modes):
    r=ROOTS[split][0];eta=noise(r,i)
    pr=np.load(verify(DIR/"zlpreload"/("score"+split))/"pred.npz")["load"][i]
    xs=np.load(verify(DIR/"zlpreload"/(split+str((i//4)*4)))/"sensed.npz")["x"][i%4]
    output=np.empty((len(options),len(modes),len(KS),len(LOADS),2,len(FIELDS)))
    for u,k in enumerate(KS):
        for a,H in enumerate(LOADS):
            trials=[object_trial(r,i,k,H,q)for q in ("carry","handover")]
            for j,kind in enumerate(options):
                p=prepare(trials[0],WAVES[kind],eta,2)
                index=NAMES.index(kind)
                np.testing.assert_array_equal(xs[u,a,index],p[0])
                k0=algebra(p[0][None])[0,0]
                for m,mode in enumerate(modes):
                    h=1. if "mask"in mode else float(pr[u,a,index])
                    khat=k0 if mode.startswith("estimated")else k
                    first=None
                    for b,t in enumerate(trials):
                        z,obs,clips=follow(t,p,eta,khat,h,"memory")
                        if b:np.testing.assert_array_equal(first,z[:2400])
                        else:first=z[:2400]
                        output[j,m,u,a,b]=metrics(z,obs,clips,khat,h,(k,H))
    assert np.isfinite(output).all()
    return output
def modes(split):return ("known_read",)if split=="tune"else("known_read","known_mask","estimated_read","estimated_mask")
def block(split,i,out):
    arms=all_arms(split);opts=modes(split)
    values=measure(split,i,arms,opts)
    np.savez(out/"values.npz",metrics=values)
    result(dict(part=split,i=i,calls=values[...,0].size,arms=arms))
def table(split):
    parts=[dep(split+str(i))for i in range(ROOTS[split][1])]
    names=json.loads((parts[0]/"result.json").read_text())["arms"]
    a=np.stack([np.load(p/"values.npz")["metrics"]for p in parts])
    return names,a
def summarize(arms,a,opts):
    rows=[];means=a.mean((3,4,5))
    for j,k in enumerate(arms):
        for m,tag in enumerate(opts):
            d=means[:,j,m].mean(0);v=a[:,j,m];b=a[:,0,m]
            violation=(v[...,39:]>b[...,39:]+1.e-7).any(-1)
            over=(v[...,39:]>b[...,39:]*1.05+1.e-7).any(-1)
            ok=(v[...,2]<b[...,2]-1.e-7)&(v[...,6]<=b[...,6]+1.e-7)&(v[...,8]<=b[...,8])&~violation
            rows.append(dict(arm=k,mode=tag,n=len(a),**dict(zip(FIELDS[:15],d[:15])),
                any_higher=float(violation.mean()),relative5=float(over.mean()),strict=int(ok.all((1,2,3)).sum())))
    return rows
def choose(out):
    labels,a=table("tune");v=summarize(labels,a,modes("tune"))
    loss=np.array([q["full"]for q in v])
    # Task objective fixed before opening the independent development roots. Keep all risks visible.
    j=int(loss.argmin())
    export(out/"tune.csv",v);result(dict(selected=labels[j],criterion="minimum mean full RMS",n=len(a),calls=a[...,0].size))
def close(out):
    labels,a=table("dev");opts=modes("dev")
    t=json.loads((dep("select")/"result.json").read_text())["selected"]
    rows=summarize(labels,a,opts)
    q=labels.index(t);rng=np.random.default_rng(49500)
    boot=rng.multinomial(len(a),np.ones(len(a))/len(a),size=20000)/len(a)
    pairs=[]
    for shift,law in ((0,"known"),(2,"estimated")):
        A=a[:,0,shift];B=a[:,q,shift+1];C=a[:,q,shift]
        for key,base,act in (("info",B,C),("prepare",A,B),("net",A,C)):
            delta=base-act
            for measure,name in enumerate(FIELDS[:15]):
                v=delta[...,measure].mean((1,2,3));lo,hi=np.quantile(boot@v,[.025,.975])
                pairs.append(dict(method=law,contrast=key,quantity=name,n=len(a),reduction=v.mean(),
                          low=lo,high=hi,improved=int((v>1.e-9).sum()),lost=int((v<-1.e-9).sum())))
        assert np.max(abs((A-B)+(B-C)-(A-C)))<1.e-9
    export(out/"cost.csv",rows);export(out/"pairs.csv",pairs)
    result(dict(n=len(a),selected=t,arms=labels,methods=opts,calls=a[...,0].size,burden_first=FIELDS[39],fields=len(FIELDS)))
def plan():
    deps=receipt("zlpreload")+F
    jobs={"tune"+str(i):Task("mx_zlprice.py",("tune",i),files=deps)for i in range(ROOTS["tune"][1])}
    jobs["select"]=Task("mx_zlprice.py",("select",),tuple(jobs))
    for j in range(ROOTS["dev"][1]):jobs["dev"+str(j)]=Task("mx_zlprice.py",("dev",j),("select",))
    jobs["summary"]=Task("mx_zlprice.py",("summary",),("select",*("dev"+str(j)for j in range(ROOTS["dev"][1]))))
    return jobs
if __name__=="__main__":
    out=Path(os.environ["MX_OUT"]);k=sys.argv[1]
    if k=="select":choose(out)
    elif k=="summary":close(out)
    else:block(k,int(sys.argv[2]),out)
