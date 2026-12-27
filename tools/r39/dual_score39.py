"""Recompute actual power, protection proxies, informativeness and changes to policy execution."""
from base39 import *
from collections import defaultdict
import dual_metric39 as meter
from dual_metric39 import D,PILOT,TEST,K,TASKS,MEASURES,POLICIES,LABELS,OUTDIR
from dual_metric39 import p,plant,data,sim


def aggregate(tag):
    true=plant.read_truth(tag)
    view,h=data.get(tag),data.get(tag,True)
    rx=plant.observed(tag)
    trace=load(plant.prefix(tag)[1],"trace")["trace"]
    assert np.isfinite(rx).all() and tuple(rx.shape[1:])==(7,8,3)
    pos=h["extra"]>0.
    assert pos.sum()==7*len(pos)//8
    n=len(pos)
    roots=dict(group=tag,task=TASKS[tag],driver=K[tag])
    out=defaultdict(list)
    chamber={}
    features=meter.evaluate(true["cost"])
    stages={m:[meter.read_stage(tag,m,step)for step in (1,2)]for m in p.NAMES}
    same=(view["packet"][::2]==view["packet"][1::2]).all((1,2))
    for model,(w,y)in stages.items():
        for a in w.values():
            np.testing.assert_array_equal(a[::2][same],a[1::2][same])
        again=p.read_more(w,rx)
        for k,b in y.items():
            np.testing.assert_array_equal(again[k],b)
            np.testing.assert_array_equal(b[::2][~pos],b[1::2][~pos])
        # Histories with the same packet key cannot make the selector depend on the hidden arm.
        joint=same[:,None]&(rx[::2]==rx[1::2]).all((2,3))
        for k in ("index","external","forecast"):
            b=y[k]
            np.testing.assert_array_equal(b[::2][joint],b[1::2][joint])
    burdens={}
    for name,(m,route)in zip(LABELS,POLICIES,strict=True):
        w,v=stages[m]
        for memory in (0,1):
            raw,each=meter.arm_values(m,route,memory,w,v,true,trace,h,features)
            q=each["prefix"]
            for a in each.values():
                np.testing.assert_array_equal(a[::2][~pos],a[1::2][~pos])
            for label,keep in (("positive",pos),("null",~pos)):
                arm=np.repeat(keep,2)
                x={k:a[keep].mean()for k,a in raw.items()}
                if label=="null":
                    for k in ("true_class","brier"):
                        x[k]=""
                count=int(keep.sum())
                changes=int(raw["command_change"][keep].sum())
                diff=int(raw["probe"][keep].sum())
                active=keep&(raw["probe"]>0)
                trials=raw["gain_mrad"][keep]
                tail=int(np.ceil(count*.05))
                out["cells"].append(dict(**roots,policy=name,read=memory,part=label,parents=count,
                    attempts=diff,over_tenth=int(diff/count>.1),changed=changes,
                    probes_with_switch=int(raw["sensor_switch"][active].sum()),
                    sensor_changes=int(raw["sensor_changes_command"][keep].sum()),
                    commitments=int(np.sum(q[arm]!=0)),total_arms=int(arm.sum()),
                    active_bad=int((raw["bad"][keep]*raw["command_change"][keep]).sum()),
                    worst_5pct_mrad=np.sort(trials)[:tail].mean(),
                    arm_min_mrad=each["gain"][arm].min(),**x))
            chamber[name,memory]=np.column_stack([raw[k][pos]for k in MEASURES])
            selected=each["burden"][np.repeat(pos,2)]
            burdens[name,memory]=selected
            if memory:
                for j in range(7):
                    use=(q==j)&np.repeat(pos,2)
                    out["frequencies"].append(dict(**roots,policy=name,prefix=j,
                       parents=int(pos.sum()),arms=int(use.sum()),
                       issued_arms=int(np.sum(each["command_changed"][use])),
                       bad_arms=int(np.sum(each["unsafe"][use])),
                       distinct=int(np.sum(v["index"][use,j,0]!=v["index"][use,j,1])),
                       gain_mrad=each["gain"][use].mean()if use.any()else "",
                       qualified_mrad=each["qualified"][use].mean()if use.any()else ""))
                if name in ("active","natural","with_sensor"):
                    z=each["burden"][np.repeat(pos,2)]
                    for eps in (0.,1.e-9,1.e-7,1.e-5,1.e-4,1.e-3,1.e-2):
                        unsafe=(z>eps).any(1)
                        g=each["gain"][np.repeat(pos,2)]
                        out["tolerance"].append(dict(**roots,policy=name,parents=int(pos.sum()),
                            tolerance=eps,bad_arms=int(unsafe.sum()),bad_parents=int(meter.event(unsafe).sum()),
                            qualified_mrad=np.where(unsafe,0.,g).mean()))
    c=meter.comparisons(chamber)
    for a in meter.actual_means(view,h,rx,trace):
        out["likelihood"].append(dict(**roots,**a))
    out["upper"].extend(meter.oracle(tag,true,pos))
    return out,c,burdens


def pooled(rows):
    result=[]
    for name in LABELS:
        for read in (0,1):
            for part in ("positive","null"):
                items=[r for r in rows if (r["policy"],r["read"],r["part"])==(name,read,part)]
                assert len(items)==len({x["group"]for x in items})
                assert len(set(x["parents"]for x in items))==1
                y=dict(policy=name,read=read,part=part,groups=len(items))
                for k,v in items[0].items():
                    if k in ("group","task","driver","policy","read","part"):
                        continue
                    a=[z[k]for z in items]
                    if k in ("parents","attempts","over_tenth","changed","probes_with_switch","sensor_changes",
                            "commitments","total_arms","active_bad"):
                        y[k]=sum(a)
                    elif k=="arm_min_mrad":
                        y[k]=min(a)
                    else:
                        y[k]=np.mean(a)if v!=""else ""
                result.append(y)
    return result


def main(pilot):
    groups=(PILOT,)if pilot else TEST
    products=defaultdict(list)
    burden=defaultdict(list)
    tests=[]
    for tag in groups:
        part,c,detail=aggregate(tag)
        tests.append(c)
        for k,w in part.items():
            products[k].extend(w)
        products["per_group"].extend(meter.benchmark(tag,[c],48*len(groups)))
        for k,w in detail.items():
            burden[k].append(w)
        print(tag,"verified",len(part["cells"]),flush=True)
    for (name,is_read),z in burden.items():
        a=np.concatenate(z)
        for j,k in enumerate(sim.COST_NAMES[1:]):
            b=a[:,j]
            products["burdens"].append(dict(policy=name,read=is_read,component=k,arms=len(b),
                positive=int((b>sim.EPS).sum()),average=b.mean(),mean_positive=np.maximum(b,0.).mean(),
                q95=np.quantile(b,.95),q99=np.quantile(b,.99),maximum=b.max()))
    products["summary"]=pooled(products["cells"])
    products["checks"]=meter.benchmark("pooled",tests,48)
    assert len(products["per_group"])==48*len(groups)and len(products["summary"])==72
    prefix="pilot_"if pilot else "dual_"
    checks={}
    for name,rows in products.items():
        path=OUTDIR/(prefix+name+".csv")
        export(path,rows)
        checks[name]=dict(count=len(rows),sha=sha(path),bytes=path.stat().st_size)
    write(OUTDIR/(prefix+"review.json"),dict(tables=checks,groups=groups,
        source={**p.source(),**signed(__file__,meter.__file__)},pilot=pilot,
        stage1=None if pilot else sha(p.FIRST),stage2=None if pilot else sha(p.SECOND),
        parents=sum(data.SPEC[k][1]for k in groups),
        worst_recompute=max(read(plant.suffix(k)[1])["cost_error"]for k in groups)))
    print([(k,r["count"])for k,r in checks.items()],flush=True)


if __name__=="__main__":
    assert sys.argv[1]in ("pilot","full")
    main(sys.argv[1]=="pilot")
