"""Evaluate a frozen cost-sensitive operating point on two further groups.
Cluster bootstrap resamples complete parents within each new group, not actions or noise draws.
"""
from mx_nrunseen import *
from mx_nrcost import forecast,losses,MODELS,changes
from kv_learn import setup
def read_set(seed,truth=False):
    v=[]
    for i in range(0,K,WIDTH):
        file=verify(DIR/"nrunseen"/nid(seed,i),False)/("truth.npz"if truth else"legal.npz")
        with np.load(file)as f:v.append(dict(f))
    return {k:np.concatenate([q[k]for q in v])for k in v[0]}
def send_forecast(seed,out):
    setup(45100)
    d=read_set(seed)
    rule=json.loads((verify(DIR/"nrcost/summary")/"result.json").read_text())
    u={k:forecast(d,k)for k in MODELS}
    method,alpha=rule["blend"].split("_");coef=float(alpha)/100
    u["blend"]=coef*u[method]+(1.-coef)*u["lh"]
    save(out/"pred.npz",**u,valid=d["gain"]>0)
    result(dict(root=seed,primary=rule["primary"],blend=rule["blend"]))
def per_parent(p,y,valid):
    up=y>DRY;mask=valid[:,None,:,None]
    h=p[:,None]
    total=lambda v:v.reshape(len(v),-1).sum(1)
    pos=up&mask;neg=(~up)&mask
    a,b,c,d=map(total,(pos,neg,pos&~h,neg&h))
    cols=[a,b,c,d]
    for k in range(4):
        s=slice(k*6,k*6+6)
        amount=np.where(pos[...,s],y[...,s],0.)
        cols.extend((total(amount),total(amount*~h[...,s])))
    return np.stack(cols,1)
def aggregate(data):
    d=data.sum(-2)
    x=data[...,2:4]/data[...,:2].clip(1)
    ok=data[...,:2]>0.
    v=(x*ok).sum(-2)/ok.sum(-2).clip(1)
    return np.concatenate((v,d[...,2:4]/d[...,:2].clip(1),d[...,5::2]/d[...,4::2].clip(1.e-12)),-1)
HEADS=("parent_miss","parent_alarm","pooled_miss","pooled_alarm","current_rms","shaft_rms","current_peak","shaft_peak")
def close_test(out):
    rule=json.loads((verify(DIR/"nrcost/summary")/"result.json").read_text());settings=rule["settings"]
    labels=dict(lh=.32,parts=.32,**{k:settings[k]["cut"]for k in ("mild","heavy","motor")},blend=settings[rule["blend"]]["cut"])
    results=[];curves=[];storage={name:[]for name in labels};details=[]
    for root in NEW:
        d=dict(np.load(dep(str(root))/"pred.npz"));truth=read_set(root,True)
        z=changes(truth)
        for key,cut in labels.items():
            flag=d[key]>cut
            q=per_parent(flag,z,d["valid"]);storage[key].append(q)
            for group,ii in (("all",np.arange(K)),("unseen",np.flatnonzero(truth["parent"]%4>=2))):
                v=aggregate(q[ii]);s=q[ii].sum(0)
                check,_,_=losses(flag[ii],z[ii],d["valid"][ii])
                np.testing.assert_allclose(v,check,rtol=1.e-9,atol=1.e-12)
                results.append(dict(root=root,method=key,cut=cut,group=group,n=len(ii),**dict(zip(HEADS,v)),
                    positive=int(s[0]),other=int(s[1]),missed=int(s[2]),alarms=int(s[3])))
            for j in range(4):
                details.append(dict(root=root,method=key,quantity=HEADS[4+j],n=K,missed_amount=q[:,5+2*j].sum(),amount=q[:,4+2*j].sum()))
    rng=np.random.default_rng(45551);boot=30000;C=16
    combined={k:np.concatenate(v)for k,v in storage.items()}
    for k in (rule["primary"],"blend"):
        ref=combined["lh"];alt=combined[k]
        delta=aggregate(alt)-aggregate(ref);runs=[]
        for step in range(0,boot,500):
            idx=np.hstack((rng.integers(K,size=(500,K)),K+rng.integers(K,size=(500,K))))
            runs.append(aggregate(alt[idx])-aggregate(ref[idx]))
        lo,hi=np.quantile(np.vstack(runs),[.025/C,1.-.025/C],axis=0)
        for m,label in enumerate(HEADS):
            curves.append(dict(method=k,reference="lh",metric=label,n=len(alt),delta=delta[m],lo=lo[m],hi=hi[m]))
    for k,tab in (("scores",results),("amounts",details),("paired",curves)):export(out/(k+".csv"),tab)
    result(dict(roots=NEW,primary=rule["primary"],blend=rule["blend"],n=2*K,bootstrap=boot,bootstrap_seed=45551,comparisons=C))
def plan():
    verify_graph("nrunseen",True)
    sig=SIG+("mx_nrunseen.py",DIR/"nrunseen/summary/done.json")
    jobs={str(k):Task("mx_nrtest.py",(k,),files=sig)for k in NEW}
    jobs["summary"]=Task("mx_nrtest.py",("summary",),tuple(jobs))
    return jobs
if __name__=="__main__":
    out=Path(os.environ["MX_OUT"])
    if sys.argv[1]=="summary":close_test(out)
    else:send_forecast(int(sys.argv[1]),out)
