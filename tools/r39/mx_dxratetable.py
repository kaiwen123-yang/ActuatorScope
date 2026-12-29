"""Quantify what came from explicit drive assumptions, learning, and extra supervision."""
import re,json
from scipy.stats import t as student
from dx_ratemetrics import *

TESTPAIRS=(("smooth","memory"),("hard","smooth"),("route","smooth"),("telemetry","smooth"),
           ("paired","telemetry"),("paired","route"),("paired","smooth"),("paired","hard"),
           ("privileged","paired"),("joint","gru_joint"),("gru_joint","gru"),("paired","joint"))
KINDS_TEST=("memory","rate_play","reversal","switch")
MAIN=((3,0),(3,1),(3,3),(3,6),(2,0),(2,3),(2,4),(2,6),(2,7),(2,10))
def fold(a):
    yield from zip(EVAL_SHAPES,a.transpose(1,0,2,3,4))
    yield "rate_play",a[:,1:3].mean(1)

def summary_data(g):
    p=verify(DIR/g/"summary")
    names=json.loads((p/"result.json").read_text())["order"]
    with np.load(p/"scores.npz")as t:r=dict(zip(names,t["scores"],strict=True))
    pooled={}
    for k,v in r.items():pooled.setdefault(re.sub("_[0-9]+$","",k),[]).append(v)
    return {k:np.mean(m,0)for k,m in pooled.items()},r

def tabulate(methods):
    results=[]
    for method,v in methods.items():
        assert v.shape==(192,5,5,3,11)
        for law,q in fold(v):
            for i,label in enumerate(CODES):
                if label=="P2_joint"and law=="memory":continue
                for j,h in enumerate(WINS):
                    results.append(dict(method=method,family=law,n=len(q),ms=h*50,metric=label,
                              **dict(zip(VARS,np.round(q[:,i,j].mean(0),9)))))
    return results

def compare(methods,pairs=TESTPAIRS):
    rows=[]
    family=len(pairs)*len(KINDS_TEST)*len(MAIN)
    for a,b in pairs:
        delta=dict(fold(methods[a]-methods[b]))
        for label in KINDS_TEST:
            for metric,idx in MAIN:
                d=delta[label][:,metric,0,idx]
                w=d.std(ddof=1)/np.sqrt(len(d))*student.ppf(1.-.025/family,len(d)-1)
                v=d.mean()
                rows.append(dict(method=a,base=b,group=label,n=len(d),metric=CODES[metric],unit=VARS[idx],
                                 mean=v,low=v-w,high=v+w,better=int(sum(d<0))))
    assert len(rows)==family
    return rows

def plan():
    for g in ("dxrateeval","dxrategru"):verify_graph(g,True)
    return {"summary":Task("mx_dxratetable.py",files=MF+tuple(DIR/g/"summary/done.json"for g in ("dxrateeval","dxrategru")))}

if __name__=="__main__":
    out=Path(os.environ["MX_OUT"])
    x,a=summary_data("dxrateeval");y,b=summary_data("dxrategru")
    models=dict(x,**y)
    export(out/"errors.csv",tabulate(models))
    paired=compare(models)
    export(out/"pairs.csv",paired)
    export(out/"seeds.csv",[r for r in tabulate(dict(a,**b))if r["ms"]==200 and r["metric"]in ("P2","P2_action")])
    result(dict(models=list(models),fits=len(a)+len(b),parents=192,paired=len(paired),groups=EVAL_SHAPES))
