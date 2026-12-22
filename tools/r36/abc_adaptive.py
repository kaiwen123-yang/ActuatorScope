"""Two prior supports mixed by marginal evidence, same nine actions and paired observations."""
from common import *
import abc_support as a,abc_info as inf,abc_score as sc
from scipy.special import softmax,logsumexp,expit
from concurrent.futures import ProcessPoolExecutor
import sys
a.GROUPS['extra']=(370124,2048)
CHANNELS=("clean","coarse","burst")
def run(index):
    k,f=index
    with np.load(f) as v:
        check(np.array_equal(v["sig"],a.source()),"signature")
        z={name:v[name] for name in ("task","par","cmd","h","seed","out","future","bank")}
    low=inf.price(z['future'].astype(float)).mean(-1)
    target=inf.price(z["out"]).mean(-1)
    mask=slice(a.CENTER*32,(a.CENTER+1)*32)
    results=[]
    for ch in CHANNELS:
        y,std=sensor(z,k,ch)
        views=[]
        for v in (0,1):
            residual=(z["bank"]-y[:,v,None])/std
            ll=(-2*np.log1p(residual**2/3)).sum((-1,-2))
            narrow=inf.costs(softmax(ll[:,mask],1),low[:,mask])
            wide=inf.costs(softmax(ll,1),low)
            # Equal outer prior. Normalize for number of hypotheses (nested, non-disjoint models).
            prob=expit(logsumexp(ll,1)-logsumexp(ll[:,mask],1)-np.log(27))
            mixed=prob[:,None]*wide+(1-prob[:,None])*narrow
            fixed=.5*(wide+narrow)
            actions=[q.argmin(1) for q in [narrow,wide,fixed,mixed]]
            y0=target[:,v];best=y0.min(1)
            regret=[inf.picked(y0,u)-best for u in actions]
            views.append(np.stack([*regret,regret[v],prob],-1))
        results.append(np.stack(views,1))
    return np.stack(results,1)
def score(tag):
    n=a.GROUPS[tag][1]
    w=sc.draws(n)
    def calc(diff):
        return [float(diff.mean()),*np.quantile(w@diff,[.025,.975]).tolist(),
                int((diff>1e-7).sum()),int((diff< -1e-7).sum())]
    with ProcessPoolExecutor(int(os.getenv("AS_WORKERS",16))) as pool:
        x=np.concatenate(list(pool.map(run,enumerate(a.files(tag)))))
    np.testing.assert_equal(x.shape,(n,3,2,6))
    check(np.isfinite(x).all(),"nonfinite")
    out={}
    for j,ch in enumerate((*CHANNELS,"balanced")):
        view=x[:,j] if j<3 else x.mean(1)
        out[ch]={}
        for v,key in enumerate(("original","continuous","paired")):
            s=view[:,v] if v<2 else view.mean(1)
            names=("small","wide","fixed","adaptive","condition_known")
            out[ch][key]=dict(prob=float(s[:,5].mean()),results={name:dict(regret=float(s[:,i].mean()),
               worst5=float(np.sort(s[:,i])[-int(np.ceil(.05*n)):].mean()),gain=calc(s[:,i]-s[:,3]))
               for i,name in enumerate(names)})
    if tag!="extra":
        original=np.load(a.ROOT/(tag+"_contrast.npz"))["x"]
        np.testing.assert_allclose(x[...,0],original[...,1]-original[...,0],atol=1e-9)
        np.testing.assert_allclose(x[...,1],original[...,4]-original[...,0],atol=1e-9)
    save(a.ROOT/(tag+"_adaptive.npz"),data=x)
    report("abc_adaptive_"+tag,root=a.GROUPS[tag][0],n=n,table=out,source=sha(Path(__file__)),
           support=a.source().tolist(),sensor=sha(TOP/"tools/r36/abc_allocation.py"))
if __name__=="__main__":
    verify()
    if sys.argv[1]=="generate":a.main(["extra"])
    else:
        from abc_allocation import sensor
        for tag in sys.argv[1:]:score(tag)
