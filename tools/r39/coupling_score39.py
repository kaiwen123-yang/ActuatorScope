"""Finite-replicate coupling envelopes, holding the controller's own exposures fixed."""
from base39 import *
from scipy.optimize import linear_sum_assignment
from scipy.stats import t as student
import itertools
import coupling39 as ex
from coupling39 import BASE,POLICY,LOOP,PILOT,KINDS,REPS,SPEC,sim

R=BASE/"report"
KEYS=("gain_mrad","qualified_mrad","bad","harm")
QUERIES=("paired","independent","lower","upper")
ANCHOR="main"
COMPARE=tuple(name for name in POLICY if name!=ANCHOR)
assert len(COMPARE)*len(KEYS)*len(QUERIES)==128


def panels(a):
    # group, repeat, physical row,... -> program, parent, repeat, arm,...
    assert a.shape[:2]==(4,REPS)
    return a.reshape(4,REPS,-1,2,*a.shape[3:]).swapaxes(1,2)


def matrix(result,base,eps):
    c=panels(result["cost"])
    b=panels(base["cost"])
    d=c[:,:,:,None]-b[:,:,None]
    g=-d[...,0]
    no=(d[...,1:]>eps).any(-1)
    fixed=panels((abs(result["command"]-base["command"])>sim.EPS).any(-1))
    q=np.where(no,0.,g)
    harmed=g< -sim.EPS
    outputs=dict(gain_mrad=g.mean(-1),qualified_mrad=q.mean(-1),bad=no.any(-1).astype("d"),
            harm=harmed.any(-1).astype("d"),exposed_bad=(no&fixed[:,:,:,None]).any(-1).astype("d"))
    changed=fixed.any(-1)
    # Each parent, program and arm separately: compare marginal means, not the max of matching differences.
    avg=c.mean(2)-b.mean(2)
    marginal=(avg[...,1:]>eps).any((-1,-2))
    return outputs,changed,marginal


def endpoints(x):
    n=x.shape[-1]
    assert n==x.shape[-2] and np.isfinite(x).all()
    rows=x.reshape(-1,n,n)
    y=np.empty((len(rows),2))
    for k,z in enumerate(rows):
        y[k,0]=z[linear_sum_assignment(z)].mean()
        y[k,1]=z[linear_sum_assignment(z,maximize=True)].mean()
    return y[:,0].reshape(x.shape[:-2]),y[:,1].reshape(x.shape[:-2])


def evaluate(x,full=True):
    n=x.shape[-1]
    same=np.diagonal(x,axis1=-2,axis2=-1).mean(-1)
    product=x.mean((-2,-1))
    distinct=(n*product-same)/(n-1.)
    values=dict(paired=same,product=product,independent=distinct)
    if full:
        low,high=endpoints(x)
        gap=np.maximum.reduce([low-same,same-high,low-distinct,distinct-high])
        assert np.max(gap)<1.e-9
        values.update(lower=low,upper=high)
    return values


def divide(n,d):
    return float(n/d)if d>0 else ""


def group(tag):
    return [BASE/"score"/(tag+s)for s in (".csv",".npz",".json")]


def load(tag,name):
    if tag!=PILOT:
        return ex.get(tag,name)
    return ex.load(ex.paths(tag,"main"if name=="selected"else name)[0])


def verify_original(tag,name,table):
    if tag==PILOT or name=="dev":
        return
    m,key=POLICY[name]
    x=ex.closed.get("control",m,key,tag)
    g=x["change"][:,:,-1,0]
    bad=(x["change"][:,:,-1,1:]>sim.EPS).any(-1)
    values=(g,np.where(bad,0.,g),bad,g< -sim.EPS)
    for k,v in zip(KEYS,values,strict=True):
        v=v.reshape(4,-1,2)
        target=v.any(-1)if v.dtype==bool else v.mean(-1)
        np.testing.assert_allclose(table[k][:,:,0,0],target,atol=1.e-9,rtol=0.)


def analyze(tag):
    base=load(tag,"dev")
    anchor=load(tag,ANCHOR)
    known=matrix(anchor,base,sim.EPS)[0]
    records=[]
    contrast={}
    invariant=[]
    for name in POLICY:
        source=load(tag,name)
        for eps in (sim.EPS,.01):
            full=eps==sim.EPS
            effects,trigger,mean_risk=matrix(source,base,eps)
            stats={}
            for key,u in effects.items():
                if key=="gain_mrad":
                    g=u-u[...,:1,:]-u[...,:,:1]+u[...,:1,:1]
                    assert abs(g).max()<1.e-9
                    invariant.append(float(abs(g).max()))
                bounds=evaluate(u,full)
                if full and name!="main"and key in KEYS:
                    # One coupling of the baseline applies to the two methods.
                    diff=evaluate(known[key]-u)
                    for q in QUERIES:
                        contrast[f"{name}__{key}__{q}"]=diff[q].mean(0)
                stats[key]=bounds
            if full:
                verify_original(tag,name,effects)
            if name=="dev":
                assert all((v["paired"]==0.).all()for v in stats.values())
                assert not trigger.any()
            for i,driver in enumerate(KINDS):
                n=len(trigger[i])
                fired=int(trigger[i].sum())
                for q in (*QUERIES,"product"):
                    if q not in stats["bad"]:
                        continue
                    analyzed={k:v[q][i].mean()for k,v in stats.items()}
                    records.append(dict(group=tag,family=SPEC[tag][3],program=driver,method=name,
                           epsilon=eps,coupling=q,parents=n,replicates=REPS,triggered=fired,
                           marginal_bad=mean_risk[i].mean(),**analyzed,
                           conditional=divide(analyzed["exposed_bad"]*n*REPS,fired)))
        print(tag,name,flush=True)
    assert len(contrast)==128 and len(records)==288
    table0,raw,r=group(tag)
    export(table0,records)
    save(raw,**contrast)
    write(r,dict(output=sha(raw),table=sha(table0),invariance=max(invariant),rows=len(records),
          original={name:sha(ex.paths(tag,name)[1])for name in POLICY}if tag!=PILOT else {},
          source=signed(__file__,ex.__file__)))
    print(tag,len(records),max(invariant))


def finish():
    combined=[]
    data=[]
    checks=[]
    for tag in LOOP:
        f,a,r=group(tag)
        sig=read(r)
        assert sha(a)==sig["output"] and sha(f)==sig["table"] and sig["source"]==signed(__file__,ex.__file__)
        assert sig["original"]=={name:sha(ex.paths(tag,name)[1])for name in POLICY}
        combined.extend(table(f))
        data.append(ex.load(a))
        checks.append(sig["invariance"])
    pairs=[]
    for m in COMPARE:
        for metric in KEYS:
            for q in QUERIES:
                key=f"{m}__{metric}__{q}"
                v=np.stack([t[key]for t in data])
                assert v.shape==(8,512)
                center=v.mean()
                se=np.sqrt(v.var(1,ddof=1).sum()/512.)/8.
                margin=se*student.isf(.025/128.,511)
                pairs.append(dict(reference="main",versus=m,metric=metric,coupling=q,parents=v.size,
                    difference=center,lower=center-margin,upper=center+margin,constant=int(margin==0.),family=128))
    summary=[]
    for m in POLICY:
        for e in (sim.EPS,.01):
            for q in (*QUERIES,"product"):
                rows=[a for a in combined if a["method"]==m and a["coupling"]==q and float(a["epsilon"])==e]
                if not rows:
                    assert q in ("lower","upper")and e==.01
                    continue
                assert len(rows)==32 and {int(x["parents"])for x in rows}=={512}
                vals={k:np.mean([float(x[k])for x in rows])for k in (*KEYS,"exposed_bad","marginal_bad")}
                n=sum(int(x["triggered"])for x in rows)
                summary.append(dict(method=m,epsilon=e,coupling=q,parents=4096,programs=4,
                     repetitions=8,triggered=n,**vals,conditional=divide(vals["exposed_bad"]*4096*4*8,n)))
    assert len(summary)==72 and len(pairs)==128
    for name,rows in (("pairs",pairs),("means",summary),("cells",combined)):
        export(R/f"coupling_{name}.csv",rows)
    write(R/"coupling_check.json",dict(main=ANCHOR,methods=POLICY,tolerance=sim.EPS,rows=len(combined),
               selection=read(ex.closed.C/"selected.json")["rule"],checks=checks,
               groups={k:sha(group(k)[-1])for k in LOOP},source=signed(__file__,ex.__file__)))
    print(len(combined),len(summary),len(pairs),max(checks))


def test():
    # Independently enumerate all bijections on small arrays, including an exactly additive matrix.
    rng=np.random.default_rng(391102)
    gaps=[]
    for n in range(2,8):
        x=rng.normal(size=(12,n,n))
        x[1]=rng.normal(size=(n,1))+rng.normal(size=(1,n))
        x[2]=1.
        x[3:6]=np.round(x[3:6])
        a=evaluate(x)
        orders=np.array(list(itertools.permutations(range(n))))
        y=x[:,np.arange(n),orders].mean(2)
        gaps.extend([float(abs(a["lower"]-y.min(1)).max()),float(abs(a["upper"]-y.max(1)).max()),
           float(abs(a["product"]-y.mean(1)).max())])
        nodiag=y[:,(orders!=np.arange(n)).all(1)]
        gaps.append(float(abs(a["independent"]-nodiag.mean(1)).max()))
    assert max(gaps)<1.e-10
    u=np.array([1.,3.])
    i=np.array([1.,2.])
    worth=(u[None]-u[:,None])*(i[:,None]<=i[None])
    value=evaluate(worth)
    assert value["paired"]==0. and value["upper"]==value["independent"]==1.
    assert value["product"]==.5
    write(R/"coupling_numeric.json",dict(groups=6,cases=72,difference=max(gaps),tests=len(gaps),
       example={k:float(v)for k,v in value.items()},source=signed(__file__,ex.__file__)))
    print("permutations",max(gaps),flush=True)


if __name__=="__main__":
    if sys.argv[1]=="test":
        test()
    elif sys.argv[1]=="report":
        finish()
    else:
        analyze(sys.argv[1])
