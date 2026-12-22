"""Development-only comparison of causal action effect correction, uncertainty, and activation."""
from common import *
import b2_values as pred,b2_valuebase as base,b2_plant as b,b2_data as data
import sys
DIR=b.HOME/"value_scores";DIR.mkdir(exist_ok=True)
def law(tag,name):
    allvalues=[]
    for s in data.SEEDS:
        with np.load(pred.path(tag,name,s)) as v:
            np.testing.assert_array_equal(v["sig"],pred.stamp(tag,name,s))
            allvalues.append(v["values"])
    return np.stack(allvalues,axis=0)
def scales(tag):
    v=base.gather(tag)
    initial,q,reference,nominal,worlds,flags=v
    check((base.anchor(q,reference)==initial[:,None]).all() or
          np.allclose(base.anchor(q,reference),initial[:,None],atol=1.e-7,rtol=1.e-8),"actual identity")
    physics=base.candidates(worlds,reference)
    physics["raw"]=np.zeros_like(physics["point"])
    return physics,reference,base.centered(q,reference),initial
def propose(x,physics,ref,alpha=1.,safety=0.,cut=0.,prototype="robust",floor=0.,truncate=12):
    # Shared permission: current information only. Apply the *first* qualifying override.
    location=physics[prototype]
    pred=x[...,:9]*base.UNIT
    dx=alpha*(pred-physics["uniform"])
    y=location+dx
    if safety:
        y=y+safety*x[...,13:]*base.UNIT
    mask=(np.arange(5)[None,None]!=ref[:,:,None])
    if cut:mask&=x[...,11]>=cut
    return base.policy(y,mask,adv=max(floor,1.e-6),end=truncate)
def perf(truth,idx):
    table=base.audit(truth,idx)
    return dict(delta=table["mean"],switch=table["switch"],up=table["up"],better=table["better"],
        worse=table["worse"],win=table["win_without_increase"],worst=table["worst"],
        by_case=[round(row[0],7)for row in table["groups"]])
def score(tag,modes):
    check(tag in ('dev','cal'),"No parameter scans on locked data")
    physics,ref,truth,initial=scales(tag)
    runs={};labels={}
    for name in ('point','uniform','low','robust','upper_quartile'):
        a=base.policy(physics[name])
        runs[name]=perf(truth,a);labels[name]=a
    for mode in modes:
        signals=law(tag,mode)
        x=signals.mean(0)
        methods={}
        def one(key,cost,**kw):
            a=propose(cost,physics,ref,**kw)
            methods[key]=perf(truth,a);labels[mode+"_"+key]=a
        for k in ("uniform","robust"):
            for v in (.25,.5,1.):
                one(f"{k}_{v}",x,alpha=v,prototype=k)
        for value in (.25,.5,.7,.85,.95):
            one(f"class_{value}",x,cut=value)
            one(f"veto_{value}",x,alpha=0.,cut=value)
        for v in (.025,.05,.1,.2):
            one(f"scale_{v}",x,safety=v)
        for v in (.1,.5,1.,2.):
            one(f"gain_{v}",x,floor=v)
        for i,s in enumerate(data.SEEDS):one("seed_"+str(s),signals[i])
        runs[mode]=methods
        print(tag,mode,[(k,round(methods[k]["delta"][0],5),methods[k]["up"]) for k in ("uniform_1.0","robust_0.25","robust_1.0","veto_0.5","class_0.5","gain_0.5")],flush=True)
        save(DIR/f"{tag}_{mode}.npz",**{k:v for k,v in labels.items() if k.startswith(mode+"_") or "_" not in k})
    report("b2_value_"+tag+"_"+modes[0],root=b.SPLITS[tag][0],parents=b.SPLITS[tag][1],summary=runs,
           source=sha(Path(__file__)),code=pred.src())
if __name__=="__main__":
    verify();score(sys.argv[1],sys.argv[2:] or pred.m.MODES)
