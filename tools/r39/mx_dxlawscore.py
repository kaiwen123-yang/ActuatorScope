"""Separate legal forecast freezing from label opening and parent-level evaluation."""
from dx_lawscore import *

def freeze(tag,out):
    setup(0)
    if tag=="ridge":
        coef=ridge_fit()
        save(out/"estimator.npz",coef=coef)
        result(dict(columns=len(coef),n=FORCE_FOLDS["train"][1]))
        return
    x,_=gather_records("check",labels=False)
    if tag=="physical":
        coef=np.load(dep("ridge")/"estimator.npz")["coef"]
        rhs=legal_ridge(x)
        y=x["physical"]
        a=y+(rhs@coef).reshape(y.shape)
        assert np.isfinite(a).all()
        save(out/"pred.npz",ridge=a,physical=y,target=2.*x["ctx"][...,12::4].max(3))
        result(dict(rows=len(y)))
        return
    k,s=tag.rsplit("_",1)
    net=load_world(k,int(s))
    y,e=predict_law(net,x)
    assert np.isfinite(y).all()
    save(out/"pred.npz",y=y)
    result(dict(model=k,seed=int(s),prefix_error=e))

def score_all(out):
    _,y=gather_records("check",inputs=False)
    with np.load(dep("physical")/"pred.npz")as f:
        target=f["target"]
        v={k:aligned_score(f[k],y,target)for k in ("physical","ridge")}
    zero=np.zeros_like(y);zero[:,:,:,1:,0]=1.e3
    v.update(unchanged=aligned_score(zero,y,target),oracle=aligned_score(y,y,target))
    errors=[]
    for k in LAW_MODELS:
        scores=[]
        for s in LAW_SEEDS:
            g=dep(f"{k}_{s}")
            a=np.load(g/"pred.npz")["y"]
            scores.append(aligned_score(a,y,target))
            errors.append(json.loads((g/"result.json").read_text())["prefix_error"])
        v[k]=np.mean(scores,axis=0)
    n=tabulate_law(v,out)
    result(dict(check=FORCE_FOLDS["check"],prefix_max=max(errors),methods=list(v),metrics=COSTS,paired=n,
                action_count=M_N,forecasts=int(np.prod(y.shape[:-1]))))
def plan():
    for k in ("dxforkforce","dxlawtrain"):verify_graph(k,True)
    jobs={"ridge":Task("mx_dxlawscore.py",("ridge",),files=SCORE_FILES),
          "physical":Task("mx_dxlawscore.py",("physical",),("ridge",))}
    for k in LAW_MODELS:
        for s in LAW_SEEDS:
            g=f"{k}_{s}";jobs[g]=Task("mx_dxlawscore.py",(g,))
    jobs["summary"]=Task("mx_dxlawscore.py",("summary",),tuple(jobs))
    return jobs
if __name__=="__main__":
    k=sys.argv[1];out=Path(os.environ["MX_OUT"])
    if k=="summary":score_all(out)
    else:freeze(k,out)
