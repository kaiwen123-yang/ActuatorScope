"""Sensitivity to halving the future step. Freeze both the initial history and the policy."""
from base39 import *
from jobs39 import job,run
import dual_metric39 as m
import dual_score39 as report
from dual_metric39 import D,TEST,PILOT,p,plant,data,sim,LABELS,MEASURES,OUTDIR

STATIC=[SRC/("dual_"+q+"39.py")for q in ("data","world","truth","value","queue","policy","metric","score","precise")]
ROOT=D/"precision"
ROOT.mkdir(exist_ok=True)
METRICS=("active","natural","direct_value","total","separation","reverse","bit",
         "with_direct","with_nodiff","with_equal","with_single","with_sensor")


def paths(tag):
    return [ROOT/(tag+tail)for tail in (".csv",".npz",".json")]


def compare(tag):
    v,h=data.get(tag),data.get(tag,True)
    rx=plant.observed(tag)
    coarse=plant.read_truth(tag)
    start=load(plant.prefix(tag)[1],"trace")
    true,x,trace=plant.front(tag,v,h,sub=8)
    fine,gap=plant.score(tag,v,h,true,x,trace,sub=8)
    a,b=map(lambda q:m.evaluate(q["cost"]),(coarse,fine))
    mask=h["extra"]>0.
    arms=np.repeat(mask,2)
    rows=[]
    higher={}
    case={}
    for name in METRICS:
        model,route=m.POLICIES[LABELS.index(name)]
        screen=m.read_stage(tag,model,1)
        old=m.read_stage(tag,model,2)
        new=p.read_more(screen,true)
        for memory in (0,1):
            before,point=m.arm_values(model,route,memory,screen,old,coarse,start["trace"],h,a)
            revised,alt=m.arm_values(model,route,memory,screen,new,fine,trace,h,b)
            np.testing.assert_array_equal(point["prefix"],alt["prefix"])
            same=point["index"]==alt["index"]
            if memory==0:
                assert same.all()
            reset=(point["unsafe"]!=alt["unsafe"])
            keep=screen["which"][:,p.ROUTES.index(route)]
            ar=np.arange(len(keep))
            changed=(true[ar,keep]!=rx[ar,keep]).any((1,2))
            assert np.all(changed|same)
            exact=same&arms
            coarse_act=coarse["sent"][ar,keep,point["index"]]
            fine_act=fine["sent"][ar,keep,alt["index"]]
            raw=fine["cost"][ar,keep,point["index"]]
            same_nominal=raw-fine["cost"][:,0,0]
            reflag=(same_nominal[:,1:]>sim.EPS).any(-1)
            real_ab=point["unsafe"]!=reflag
            fields=dict(group=tag,task=data.TASKS[tag],driver=data.K[tag],policy=name,read=memory,arms=int(arms.sum()),
                rx_different=int((changed&arms).sum()),chosen_different=int((~same&arms).sum()),
                issued_different=int(((abs(coarse_act-fine_act)>1.e-12).any(1)&arms).sum()),
                bad_changed=int((reset&arms).sum()),bad_changed_same_plan=int((reset&exact).sum()),
                bad_changed_fixed_plan=int((real_ab&arms).sum()),
                max_gain_difference=float(abs(point["gain"][arms]-alt["gain"][arms]).max()))
            for metric in MEASURES:
                fields["old_"+metric]=before[metric][mask].mean()
                fields["new_"+metric]=revised[metric][mask].mean()
            rows.append(fields)
            case[name,memory]=np.column_stack([revised[k][mask]for k in MEASURES])
    for key,value in m.comparisons(case).items():
        higher[key]=value
    f,y,r=paths(tag)
    export(f,rows)
    save(y,**higher)
    write(r,dict(summary=sha(f),statistics=sha(y),truth=sha(plant.suffix(tag)[-1]),gap=gap,
                 rows=len(rows),simulations=len(rx)*7*17,source=signed(*STATIC),
                 upstream=None if tag==PILOT else sha(p.SECOND)))
    print(tag,len(rows),gap,flush=True)


def totals(tags):
    details=[]
    groups=[]
    pairs=[]
    stamps={}
    for tag in tags:
        f,y,r=paths(tag)
        check=read(r)
        assert check["source"]==signed(*STATIC)and check["gap"]<1.e-9 and check["rows"]==24
        assert check["summary"]==sha(f) and check["statistics"]==sha(y)
        assert check["truth"]==sha(plant.suffix(tag)[-1])
        details.extend(table(f))
        a=load(y)
        groups.append(a)
        pairs.extend(m.benchmark(tag,[a],48*len(tags)))
        stamps[tag]=sha(r)
    prefix="pilot_"if tags==(PILOT,)else "dual_"
    outputs=[OUTDIR/(prefix+s+".csv")for s in ("refine","refine_cells","refine_groups")]
    export(outputs[0],m.benchmark("pooled",groups,48))
    export(outputs[1],details)
    export(outputs[2],pairs)
    write(OUTDIR/(prefix+"refine.json"),dict(records=stamps,outputs={f.name:sha(f)for f in outputs},
          profiles=len(details),simulations=sum(read(paths(tag)[2])["simulations"]for tag in tags),
          source=signed(*STATIC)))
    print(len(details),len(pairs),flush=True)


def graph():
    first=[job("score",["dual_score39.py","full"],
            [OUTDIR/("dual_"+k+".csv")for k in ("cells","summary","checks","per_group","burdens","likelihood",
                    "tolerance","frequencies","upper")]+[OUTDIR/"dual_review.json"],
            sources=STATIC,inputs=[OUT/"state/dualtree.report.json",p.SECOND])]
    for tag in TEST:
        first.append(job(tag,["dual_precise39.py","compare",tag],paths(tag),
                   sources=STATIC,inputs=[OUT/"state/dualtree.report.json",p.SECOND,plant.suffix(tag)[-1]]))
    first.append(job("all",["dual_precise39.py","totals"],
           [OUTDIR/("dual_"+name)for name in ("refine.json","refine.csv","refine_cells.csv","refine_groups.csv")],
           deps=TEST,sources=STATIC))
    return first


if __name__=="__main__":
    if "pilot"in sys.argv:
        compare(PILOT)
        totals((PILOT,))
    elif "compare"in sys.argv:
        compare(sys.argv[-1])
    elif "totals"in sys.argv:
        totals(TEST)
    else:
        run("dualtotals",graph(),dict(cpu=5,gpu=1),check="--check"in sys.argv)
