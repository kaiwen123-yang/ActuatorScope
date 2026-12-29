"""Aggregate per independent parent. No branch, timestamp or fit-seed pseudoreplication."""
import json,re
from scipy.stats import t as student
from dx_bench import *
TARGETS=(("gru","raw"),("residual","gru"),("structured","residual"),("joint","structured"),("gru_joint","gru"),
         ("joint","gru_joint"),("gn3","gru"),("wide","gn3"),("online","wide"),("integer","online"),
         ("effects","readings"),("effects","diagonal"),("multitask","effects"),
         ("shared","effects"),("shared","online"),("shared","integer"),("shared","wide"),("shared","joint"),
         ("shared","gru_joint"),("weak","shared"))

def gather():
    raw={}
    for g in ("dxmargin","dxpost"):
        p=verify(DIR/g/"summary")
        data=json.loads((p/"result.json").read_text())
        with np.load(p/"errors.npz")as f:
            if "floor"in f:floor=f["floor"]
            for k,v in zip(data["methods"],f["scores"],strict=True):
                assert k not in raw
                raw[k]=v
    fam={}
    for key,value in raw.items():fam.setdefault(re.sub("_[0-9]+$","",key),[]).append(value)
    assert all(len(v) in (1,3)for v in fam.values())
    return {k:np.mean(s,0)for k,s in fam.items()},raw,floor

def interval(a,k):
    v=a.mean();se=a.std(ddof=1)/np.sqrt(len(a))
    radius=student.ppf(1.-.025/k,len(a)-1)*se
    return dict(mean=float(v),low=float(v-radius),high=float(v+radius),better=int(sum(a<0)),n=len(a))

def build(out):
    data,raw,floor=gather()
    detail=table(data)
    export(out/"errors.csv",detail)
    # Each comparison at the two main coordinates plus the four safety/force readouts.
    # The declared family of intervals is over both groups and all comparisons.
    contrasts=[]
    names=("catalog","unswitched","switch")
    metrics=((3,0),(3,1),(3,3),(3,6),(2,3),(2,4),(2,6),(2,7),(2,10))
    count=len(TARGETS)*len(names)*len(metrics)
    for model,base in TARGETS:
        by=dict(pooled(data[model]-data[base]))
        for family in names:
            for metric,coord in metrics:
                a=by[family][:,metric,0,coord]
                contrasts.append(dict(candidate=model,reference=base,family=family,metric=QUESTIONS[metric],
                                      variable=VARS[coord],ms=200,**interval(a,count)))
    assert len(contrasts)==count
    export(out/"paired.csv",contrasts)
    # Annotate the unavoidable two-future RMS *norm* lower bound by triangle inequality.
    q=[]
    for i,k in enumerate(QUESTIONS[:-1]):
        for j,h in enumerate(WINS):
            q.append(dict(metric=k,ms=h*50,**dict(zip(VARS,floor[:,i,j].mean(0)))))
    export(out/"twins.csv",q)
    # Independent training-seed audit of main P2 metrics.
    audit=[r for r in table(raw)if r["family"]in names and r["metric"]in ("P2","P2_action")and r["ms"]==200]
    export(out/"seeds.csv",audit)
    result(dict(fits=len(raw),methods=list(data),parents=SHIFT,seed=SPLIT["check"][0],families=TRAINING,
                contrasts=count,rows=len(detail),units=VARS,windows=[v*50 for v in WINS],
                supervised="development only",norm="component RMS per parent then arithmetic mean",
                unknown=("rate","play","switch")))

def plan():
    for k in ("dxmargin","dxpost"):verify_graph(k,True)
    return {"summary":Task("mx_dxcompare.py",files=BENCH+tuple(DIR/k/"summary"/"done.json"for k in ("dxmargin","dxpost")))}

if __name__=="__main__":build(Path(os.environ["MX_OUT"]))
