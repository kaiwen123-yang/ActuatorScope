"""Freeze the on-menu ABC decisions before scoring. Each forecaster sees identical candidates."""
from mx_ofmenu import *
from mx_ofcompare import WCMP,WSEED,read_net,predict_w,estimate,OF_SEEDS,restore,statistic,forecast
P_INPUT=CINPUT+WCMP+("mx_ofmenu.py","mx_ofcompare.py",DIR/"ofmenu/summary/done.json",DIR/"ofcompare/summary/done.json")
POLICIES=("gain","blend","joint","recurrent","repeat","drive","prob_only","amount_only","cautious")
def choose(cost,gain):
    usable=np.zeros_like(gain,bool);usable[:,DEPLOY]=gain[:,DEPLOY]>0.
    return np.where(usable.any(1),np.where(usable,cost,np.inf).argmin(1),0)
def appraise(p,gain,scale,threshold,method):
    risk=statistic(p["prob"])
    # Predicted incremental effort across 24 non-interchangeable channels. Max protects a single motor.
    margin=np.log1p(risk/np.maximum(threshold,1.e-4))
    upper=p["amount"][...,2]
    severity=np.log1p(np.maximum(upper,0.)/scale)
    score=lambda z:.55*z.max(-1)+.45*z.mean(-1)
    task=np.log1p(gain/.002)
    a=score(margin);b=score(severity)
    if method=="prob_only":return a-.42*task
    if method=="amount_only":return b-.42*task
    if method=="cautious":return a+.45*b-.06*task
    return a+.45*b-.42*task
def policy_bank(d):
    cut=json.loads((verify(DIR/"ofcompare/summary")/"result.json").read_text())["cuts"]
    scale=np.asarray(json.loads((verify(DIR/"offit/summary")/"result.json").read_text())["cut"])
    gain=d["gain"]
    prev=.75*forecast(d,"motor")+.25*forecast(d,"lh")
    margin=np.log1p(prev/np.asarray(cut["blend"]))
    costs=[-gain,.55*margin.max(-1)+.45*margin.mean(-1)-.42*np.log1p(gain/.002)]
    for k in ("joint","recurrent","repeat","drive"):
        if k=="joint":p=estimate(d,[restore(k,s)for s in OF_SEEDS])
        else:p=predict_w(d,[read_net(k,s)for s in WSEED])
        costs.append(appraise(p,gain,scale,np.asarray(cut[k]),k))
    for k in POLICIES[-3:]:costs.append(appraise(p,gain,scale,np.asarray(cut["drive"]),k))
    assert np.isfinite(costs).all()
    sel=np.stack([choose(v,gain)for v in costs],1)
    return dict(picked=sel,cost=np.stack(costs,1),pred=p["amount"],risk=statistic(p["prob"]))
def bid(r,i):return f"b{r}_{i}"
def batch_pick(r,i,out):
    setup(46200);data=[]
    for j in range(i,i+6):
        with np.load(verify(DIR/"ofmenu"/cid(r,j))/"legal.npz")as z:data.append(dict(z))
    d={k:np.concatenate([x[k]for x in data])for k in data[0]}
    v=policy_bank(d)
    save(out/"choices.npz",**{k:z.reshape(6,3,*z.shape[1:])for k,z in v.items()})
    result(dict(root=r,i=i))
def close(out):
    rows=[]
    for r in CPARENTS:
        choices=np.concatenate([np.load(dep(bid(r,i))/"choices.npz")["picked"]for i in range(0,72,6)])
        for j,k in enumerate(POLICIES):
            a=choices[:,:,j]
            rows.append(dict(root=r,method=k,n=a.size,agree=int((a==a[:,:1]).all(1).sum()),
                        **dict(zip(OPTIONS,np.bincount(a.ravel(),minlength=len(OPTIONS)).tolist()))))
    export(out/"counts.csv",rows);result(dict(roots=CPARENTS,options=OPTIONS,methods=POLICIES))
def plan():
    for g in ("ofcompare","ofmenu"):verify_graph(g,True)
    jobs={bid(r,i):Task("mx_ofpick.py",(r,i),files=P_INPUT)for r in CPARENTS for i in range(0,72,6)}
    jobs["summary"]=Task("mx_ofpick.py",("summary",),tuple(jobs))
    return jobs
if __name__=="__main__":
    out=Path(os.environ["MX_OUT"])
    if sys.argv[1]=="summary":close(out)
    else:batch_pick(int(sys.argv[1]),int(sys.argv[2]),out)
