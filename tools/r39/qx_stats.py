"""Descriptive parent-paired contrasts. Resample systems within a root, never their siblings."""
import numpy as np,csv,json
from pathlib import Path
from mx_flow import DIR,verify,dep,Task,result,verify_graph
from mx_qxmenu import name,ids,ROOTS
def export(p,rows):
    with p.open('w',newline='')as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n')
        w.writeheader();w.writerows(rows)
def parents():
    return np.arange(144)%72
def panels():
    a=parents();z=np.arange(144)
    return (("all",z),("r31",z[:72]),("r32",z[72:]),("new_family",z[a%4>=2]),("fit_family",z[a%4<2]))
def compare(tags,x,names,pairs,fields=()):
    # x: parent x method x metric. Exploratory unadjusted 95% intervals.
    assert x.shape==(144,len(tags),len(names)) and np.isfinite(x).all()
    rows=[];pairsout=[]
    for label,ix in panels():
        y=x[ix];means=y.mean(0);V=len(ix)
        for t,z in zip(tags,means):
            rows.append(dict(group=label,method=t,n=V,**dict(zip(names,z))))
        if label=="all":
            rng=np.random.default_rng(47991)
            K=np.concatenate([rng.multinomial(72,np.ones(72)/72,size=10000)for _ in range(2)],1)
            for left,right in pairs:
                q=y[:,tags.index(left)]-y[:,tags.index(right)]
                ci=np.quantile(K@q/144.,[.025,.975],axis=0)
                for a,f in enumerate(names):
                    if fields and f not in fields:continue
                    pairsout.append(dict(method=left,reference=right,metric=f,n=V,delta=q[:,a].mean(),
                        low=ci[0,a],high=ci[1,a],lower=int((q[:,a]<-1e-10).sum()),higher=int((q[:,a]>1e-10).sum())))
    return rows,pairsout
def receipt(g):
    verify_graph(g,True)
    wrappers=list(DIR.glob(g+".wrapper.??????.exit"));assert len(wrappers)==1 and int(wrappers[0].read_text())==0
    x=json.loads((DIR/g/"manifest.json").read_text())
    return tuple(DIR/g/k/"done.json"for k in x["spec"])
