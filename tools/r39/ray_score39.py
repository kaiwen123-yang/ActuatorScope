"""Whole-prefix paired contrasts; compact report tables by policy and distribution."""
from base39 import *
import ray_loop39 as experiment
import control_score39 as old
from ray_loop39 import JOBS,BASE,TAGS,SPEC,KINDS,CLOCK,profile,subset
from loop39 import METRICS
from jobs39 import job,run

TABLES=("ray_summary","ray_cells","ray_pairs","ray_burdens","ray_override")


def comparisons():
    rows=[]
    for m,q,r in JOBS:
        if q!="mean_dir":
            rows.append(((m,q,r),(m,"mean_dir",r)))
        if q=="ray" and m!="joint":
            rows.append((("joint","ray",r),(m,q,r)))
    for r in ("native","strict15"):
        for q in ("free","robust"):
            rows.append((("joint","ray",r),("joint",q,r)))
    assert len(set(rows))==len(rows)
    return rows


def reports():
    return [BASE/f"{k}.csv"for k in TABLES]+[BASE/"replay.json"]


def rule(m,q,r):
    return f"{m}_{q}_{r}"


def report():
    summary,cells,pairs,pressure,overrides=[[]for _ in TABLES]
    all0={}
    references={}
    checks={}
    for model,search,policy in JOBS:
        label=rule(model,search,policy)
        parts=[]
        for tag in TAGS:
            f,p=experiment.outputs(model,search,policy,tag)
            r=read(p)
            assert r["sha"]==sha(f)and r["meta"]["dependencies"]==experiment.version()
            checks[p.name]=sha(p)
            bank=load(f)
            if tag not in references:
                references[tag]=bank["base"]
            np.testing.assert_array_equal(references[tag],bank["base"])
            keep=[]
            for stage,j in [("once",0),("loop",3)]:
                values=old.controls(*old.flags(bank,j))
                raw=np.stack([values[x]for x in (*METRICS,"exposed_bad")],axis=-1)
                keep.append(raw)
                for i,k in enumerate(KINDS):
                    a=raw[i]
                    group=dict(tag=tag,case=SPEC[tag][3],program=k,model=model,search=search,rule=policy,stage=stage)
                    d=bank["change"][i,:,j]
                    count=int(a[:,4].sum())
                    bad=int(a[:,5].sum())
                    cells.append(dict(**group,parents=len(a),**dict(zip(METRICS,a.mean(0)[:5])),
                        active=count,bad_active=bad,risk=bad/count if count else "",
                        severe=(d[:,1:]>.01).any(1).reshape(-1,2).any(1).mean(),
                        worst_mrad=a[:,1].min(),tail05_mrad=np.sort(a[:,1])[:26].mean()))
                    if stage=="loop":
                        for col,name in enumerate(experiment.ref.sim.COST_NAMES[1:],1):
                            pressure.append(dict(**group,measure=name,mean=d[:,col].mean(),
                              active=int((d[:,col]>1.e-7).sum()),severe=int((d[:,col]>.01).sum()),maximum=d[:,col].max()))
                        for td,tick in enumerate(CLOCK):
                            choice=bank["choice"][i,:,td]
                            planned=bank["first"][i,:,td]
                            overrides.append(dict(**group,tick=tick,arms=len(choice),
                                eligible_count=bank["count"][i,:,td].mean(),changed=int((planned>=0).sum()),
                                chosen_new=int((choice>=13).sum()),initial_pass=int((choice<10).sum()),
                                hold=int((choice==0).sum())))
            parts.append(np.stack(keep))
        x=np.stack(parts)
        assert x.shape==(4,2,4,512,6)
        all0[model,search,policy]=x
        for j,stage in enumerate(("once","loop")):
            a=x[:,j].mean(axis=(0,1,2))
            count=int(x[:,j,:,: ,4].sum())
            bad=int(x[:,j,:,:,5].sum())
            local=[v for v in cells if (v["model"],v["search"],v["rule"],v["stage"])==(model,search,policy,stage)]
            assert len(local)==16
            np.testing.assert_allclose(a[:5],[np.mean([v[k]for v in local])for k in METRICS],rtol=0.,atol=1.e-10)
            summary.append(dict(model=model,search=search,rule=policy,stage=stage,parents=2048,
                 **dict(zip(METRICS,a[:5])),active=count,bad_active=bad,conditional=bad/count if count else "",
                 severe=np.mean([v["severe"]for v in local]),worst_mrad=min(v["worst_mrad"]for v in local)))
    contrasts=comparisons()
    for a,b in contrasts:
        for j,stage in enumerate(("once","loop")):
            for i,k in enumerate(METRICS):
                meta=dict(first=rule(*a),second=rule(*b),stage=stage,measure=k)
                x,y=[all0[m][:,j,:,:,i].mean(1)for m in (a,b)]
                pairs.append(dict(**meta,**old.pair(x,y,10*len(contrasts))))
    tables=summary,cells,pairs,pressure,overrides
    files=reports()
    for f,x in zip(files[:-1],tables,strict=True):
        export(f,x)
    write(files[-1],dict(rows=list(map(len,tables)),parents=2048,episodes=len(JOBS)*4*2*2048,inputs=checks,
                 paired=len(contrasts),hashes={f.name:sha(f)for f in files[:-1]},source=sha(__file__)))
    print([len(q)for q in tables],flush=True)


def graph():
    keys=[]
    for a in JOBS:
        name=rule(*a)
        paths=[f for tag in TAGS for f in experiment.outputs(*a,tag)]
        keys.append(name)
        yield job(name,["ray_loop39.py",*a],paths,pool="gpu",inputs=[BASE/"interface.json",BASE/"split.json",
            experiment.fc.net.MODELS/"locked.json"],sources=[SRC/"rays39.py",SRC/"ray_data39.py",SRC/"ray_score39.py"])
    yield job("summary",["ray_score39.py","report"],reports(),deps=keys,sources=[SRC/"ray_loop39.py",SRC/"control_score39.py"])


if __name__=="__main__":
    if "report"in sys.argv:
        report()
    elif "test"in sys.argv:
        print(len(JOBS),len(comparisons()),len(reports()))
    else:
        run("rays",graph(),dict(cpu=1,gpu=4),reserve=12900,check="--check"in sys.argv)
