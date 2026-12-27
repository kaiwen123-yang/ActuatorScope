"""Charge the actual full episode and compare the informed action against the best direct plan."""
from base39 import *
from collections import defaultdict
from scipy.stats import t as student
import recourse_choice39 as choice
from recourse_choice39 import Y,d,net,sim,ROUTES,METHODS,MODES,TEST,PILOT

R=Y/"report"
METRICS=("gain_mrad","qualified_mrad","bad","harm")
NAMES=[*ROUTES,*["with_"+m for m in METHODS[1:]]]
TESTS=[*NAMES[1:],"DID_direct","DID_natural","only_mass","only_response","masked"]
assert len(NAMES)==12 and len(TESTS)==16


def source():
    return {**choice.source(),**signed(__file__)}


def draw(a):
    return .5*(a[::2].astype("d")+a[1::2])


def anyarm(a):
    return np.logical_or(a[::2],a[1::2]).astype("d")


def comparison(rows):
    result={}
    for key in TESTS:
        if key.startswith("DID_"):
            base=key[4:]
            x=(rows["informed","read"]-rows["informed","masked"])-(rows[base,"read"]-rows[base,"masked"])
        elif key in ("only_mass","only_response","masked"):
            x=rows["informed","read"]-rows["informed",key.replace("only_","")]
        else:
            x=rows["informed","read"]-rows[key,"read"]
        assert x.shape[1]==4 and np.isfinite(x).all()
        result[key]=x
    return result


def files(tag):
    return [Y/"scores"/(tag+s)for s in (".csv",".npz",".json")]


def group(tag):
    v=d.get(tag)
    h=sim.truth(tag)
    cost=h["cost"]
    delta=cost-cost[:,:1,:1]
    g=-delta[...,0]
    unsafe=(delta[...,1:]>1.e-7).any(-1)
    grade=np.where(unsafe,0.,g)
    large=(delta[...,1:]>.01).any(-1)
    baseline=h["sent"][:,0,0]
    positive=h["amplitude"]>0.
    roles=len(positive)
    assert int(positive.sum())==7*roles//8
    r=np.arange(len(cost))
    records=[]
    raw={}
    burdens={}
    selected={}
    observed=sim.observed(tag)
    same=(v["packet"][::2]==v["packet"][1::2]).all((1,2))
    pairs=same[:,None]&(observed[::2]==observed[1::2]).all((2,3))
    for method in METHODS:
        a,first,later=choice.fetch(tag,method)
        if tag!=PILOT:
            f=load(choice.files(method)[0])
            another=choice.choose(first,v,f[d.TASKS[tag]],f["coefficient"])
            for name in a:
                np.testing.assert_array_equal(a[name],another[name])
        np.testing.assert_array_equal(a["route"][::2][same],a["route"][1::2][same])
        np.testing.assert_array_equal(later["index"][::2][pairs],later["index"][1::2][pairs])
        np.testing.assert_array_equal(first["blind"],later["index"][:,:,0])
        for z in (h["sent"],cost,a["route"],later["index"]):
            np.testing.assert_array_equal(z[::2][~positive],z[1::2][~positive])
        assert not np.any(later["index"]==1)
        original=choice.targets(h,later["index"])
        est=a["forecasts"]
        for i,name in enumerate(ROUTES):
            if method!="inside"and i:
                continue
            key=name if method=="inside"else "with_"+method
            p=a["route"][:,i]
            p0=a["route"][:,1]
            for mode,move in enumerate(MODES):
                observed_choice=later["index"][r,p,mode]
                alternate=later["index"][r,p,0]
                addr=r,p,observed_choice
                change=(abs(h["sent"][addr]-baseline)>1.e-7).any(1)|(p!=0)
                actual=h["sent"][addr]
                masked=h["sent"][r,p,alternate]
                difference=abs(actual-masked)>1.e-7
                assert not difference[:,0].any()
                assert not difference[alternate==observed_choice].any()
                gain,qual,bad=g[addr],grade[addr],unsafe[addr]
                active=p!=p0
                shock=delta[addr][:,1:]
                channel=r,p
                y=original[channel]
                forecast=est[channel]
                values=dict(gain_mrad=draw(gain),qualified_mrad=draw(qual),bad=anyarm(bad),harm=anyarm(gain< -1.e-7),
                    large=anyarm(large[addr]),triggered=anyarm(change),probe=anyarm(p!=0),instead=anyarm(active),
                    revised=anyarm(observed_choice!=alternate),issued=anyarm(difference.any(1)),first=anyarm(difference[:,1]),
                    worst_mrad=np.minimum(gain[::2],gain[1::2]),arm_bad=draw(bad),
                    estimated_direct=draw(forecast[:,0]),actual_direct=draw(y[:,0]),
                    estimated_extra=draw(forecast[:,1]),actual_extra=draw(y[:,1]),
                    burden_index=draw(shock.clip(min=0.).max(1)/.01))
                if move in ("read","masked"):
                    if move=="read":
                        external=later["external"][channel]
                        position=later["q"][channel]
                    else:
                        external=first["prob"][:,0]*first["rho"]
                        position=(first["prob"]*first["head"][channel][:,:,-1,4]).sum(1)
                    values["external_mae_Nm"]=draw(abs(external-h["torque"]))
                    values["position_mae_mrad"]=1.e3*draw(abs(position-h["end"][channel][:,0]))
                raw[key,move]=np.column_stack([values[k][positive]for k in METRICS])
                if move=="read":
                    selected[key]=(p,actual)
                    if method=="inside":
                        burdens[key]=shock[np.repeat(positive,2)]
                for label,mask in (("positive",positive),("null",~positive)):
                    n=int(mask.sum())
                    gate=mask&(values["instead"]>0)
                    row=dict(group=tag,driver=d.K[tag],task=d.TASKS[tag],tier=d.TIER[tag],part=label,
                        policy=key,reading=move,parents=n,same_initial=int((same&mask).sum()),
                        changed_prefix=int(gate.sum()),above_tenth=int(gate.sum()/n>.1),
                        nonzero=int(values["probe"][mask].sum()),new_command=int(values["issued"][mask].sum()),
                        changed=int(values["triggered"][mask].sum()),risen=int(values["bad"][mask].sum()),
                        worst_five_mrad=np.sort(values["gain_mrad"][mask])[:int(np.ceil(.05*n))].mean(),
                        min_arm_mrad=values["worst_mrad"][mask].min(),
                        **{k:x[mask].mean()for k,x in values.items()})
                    for label0 in ("external_mae_Nm","position_mae_mrad"):
                        row.setdefault(label0,"")
                    records.append(row)
    assert len(records)==len(NAMES)*len(MODES)*2
    assert len(raw)==48
    # If first actions coincide, the policy receives the identical observed history and selects identically.
    for name in ("natural","direct","nominal","analytic","opposite"):
        a,b=selected["informed"],selected[name]
        mask=a[0]==b[0]
        np.testing.assert_array_equal(a[1][mask],b[1][mask])
    return records,comparison(raw),burdens


def step(tag):
    rows,c,burden=group(tag)
    f,w,r=files(tag)
    export(f,rows)
    save(w,**c,**{"load_"+k:y for k,y in burden.items()})
    write(r,dict(first=sha(d.FIRST),second=sha(d.LATER),result=sha(sim.paths(tag)[-1]),data=sha(f),
         pairs=sha(w),rows=len(rows),source=source()))
    print(tag,len(rows),flush=True)


def summarize():
    cells=[]
    tests=[]
    tributes=[]
    pooled=[]
    stamps={}
    for tier in ("original","mixed"):
        groups=[tag for tag in TEST if d.TIER[tag]==tier]
        assert len(groups)==12
        records=[]
        stats=[]
        for tag in groups:
            f,w,r=files(tag)
            item=read(r)
            assert item==dict(first=sha(d.FIRST),second=sha(d.LATER),result=sha(sim.paths(tag)[-1]),data=sha(f),
                       pairs=sha(w),rows=96,source=source())
            assert read(sim.paths(tag)[-1])["gap"]<1.e-9
            records.extend(table(f))
            stats.append(load(w))
            stamps[tag]=sha(r)
        export(R/f"recourse_{tier}.csv",records)
        cells.extend(records)
        for key in TESTS:
            x=np.stack([v[key]for v in stats])
            assert x.shape==(12,224,4)
            mean=x.mean((0,1))
            se=np.sqrt(x.var(1,ddof=1).sum(0)/224)/12.
            margin=student.isf(.025/64.,223)*se
            for j,m in enumerate(METRICS):
                tests.append(dict(tier=tier,versus=key,metric=m,parents=2688,groups=12,family=64,
                  estimate=mean[j],lower=mean[j]-margin[j],upper=mean[j]+margin[j],
                  positive=int((x[...,j]>1.e-10).sum()),negative=int((x[...,j]<-1.e-10).sum()),
                  identical=int((abs(x[...,j])<=1.e-10).sum())))
        for name in ROUTES:
            x=np.concatenate([v["load_"+name]for v in stats])
            assert x.shape==(5376,12)
            for j,k in enumerate(sim.sim.COST_NAMES[1:]):
                q=x[:,j]
                tributes.append(dict(tier=tier,method=name,component=k,arms=len(q),average=q.mean(),
                    positive=np.maximum(q,0.).mean(),over=int((q>1.e-7).sum()),p95=np.quantile(q,.95),
                    p99=np.quantile(q,.99),maximum=q.max()))
        categories=defaultdict(list)
        for row in records:
            categories[row["policy"],row["reading"],row["part"]].append(row)
        for (name,mode,part),rows in categories.items():
            assert len(rows)==12
            vals={}
            for k in rows[0]:
                if k in ("policy","reading","part","tier","group","driver","task"):
                    continue
                a=[z[k]for z in rows]
                if k in ("parents","same_initial","changed_prefix","above_tenth","nonzero","new_command","changed","risen"):
                    vals[k]=sum(map(int,a))
                elif a[0]=="":
                    vals[k]=""
                else:
                    vals[k]=(min if k=="min_arm_mrad"else np.mean)([float(v)for v in a])
            pooled.append(dict(tier=tier,policy=name,reading=mode,part=part,groups=len(rows),**vals))
    assert len(tests)==128 and len(pooled)==192 and len(cells)==2304
    export(R/"recourse_pairs.csv",tests)
    export(R/"recourse_summary.csv",pooled)
    export(R/"recourse_burden.csv",tributes)
    write(R/"recourse_review.json",dict(groups=stamps,source=source(),new=6144,fit=6144,tests=len(tests),
        max_error=max(read(sim.paths(k)[1])["gap"]for k in TEST),first=sha(d.FIRST),second=sha(d.LATER)))
    print(len(tests),len(pooled),len(cells),flush=True)


def pilot():
    r,x,g=group(PILOT)
    assert len(x)==16
    write(R/"recourse_score_pilot.json",dict(source=source(),comparisons=len(x),rows=len(r),shapes={k:a.shape for k,a in g.items()},
           prefix=read(sim.paths(PILOT)[1])))
    print(len(r),len(x),flush=True)


if __name__=="__main__":
    stage=sys.argv[1]
    if stage=="pilot":
        pilot()
    elif stage=="summary":
        summarize()
    else:
        step(stage)
