"""I4 fixed signed-cost controller. Six paired factors, separate from K's learned selector."""
from base39 import *
import branch_score39 as old
import admission_evaluate39 as control
from arrival_truth39 import pr,d,ROOT,KEY,K,ROLE,PHASE,CASE
import arrival_truth39 as truth
from jobs39 import job,run

ORDER=pr.OPTIONS
LEVELS=d.LEVELS
CORE=old.CORE
RECORD=(*CORE,"changed","denied_mrad","regret_mrad","current_A","estimate_angle_mrad",
        "zero_shaft_Nm","action_shaft_Nm","interaction_angle_mrad","zero_angle_mrad","arm_bad",
        "large","bad_changed","different_actions","grid_sole_mrad","grid_sole_arms","upper","shared")
BASE=ROOT/"independent"
BASE.mkdir(exist_ok=True,parents=True)
PILOT=ROOT/"report/arrival_measure_pilot.json"
FINAL=BASE/"arrival_measured.json"
EXTRA=("mix","onset","mix_by_onset","fast","slow")
STATIC=[Path(q.__file__)for q in (old,control,truth,pr,d)]
assert len(ORDER)==15 and len(LEVELS)==6 and len(CORE)==9


def source():
    return {**control.source(),**signed(__file__,*STATIC)}


def ledger(x,label,object_info):
    value=old.judge(x,label,object_info)
    change=old.sim.effects(label["cost"])
    useful=np.where((change[...,1:]<=old.sim.EPS).all(-1),change[...,0],0.)
    delta=x["expected"]-x["expected"][:,:1]
    ok=(np.delete(delta[...,1:],6,axis=2)<=old.sim.EPS).all(-1)&(-delta[...,0]>.01)
    ok[:,0]=True
    extra=np.where(ok,useful,0.).max(1)-np.where(x["eligible"],useful,0.).max(1)
    assert (extra>=-1.e-11).all()
    value.update(grid_sole_mrad=old.summarize(extra),grid_sole_arms=old.summarize(extra>1.e-12),
                 upper=label["upper"],shared=label["shared"])
    return np.column_stack([value[k]for k in RECORD])


def output(group):
    f=BASE/(group+".npz")
    return f,f.with_suffix(".json")


def compute(group):
    records=[]
    masks=[]
    equal=[]
    assert group in d.HELD
    for tag in d.SETS[group]:
        actual=truth.get(tag)
        plant=d.get(tag,True)
        positive=plant["extra"]>0.
        assert positive.sum()==448
        rows=[]
        for name in ORDER:
            pred=pr.read_one(tag,name)
            data=[]
            for i,cut in enumerate(PHASE):
                strip=lambda a:{k:q[i]for k,q in a.items()}
                values=ledger(strip(pred),strip(actual),plant)
                check=control.effect(actual,pred["picked"][i],i)[0]
                np.testing.assert_allclose(values[:,[RECORD.index(k)for k in control.CORE]],check,
                                           atol=1.e-11,rtol=0.)
                data.append(values)
            rows.append(np.stack(data))
        records.append(np.stack(rows))
        masks.append(positive)
        equal.append(actual["equal"])
        print(tag,len(rows),flush=True)
    for x in masks[1:]:
        np.testing.assert_array_equal(masks[0],x)
    f,r=output(group)
    save(f,metrics=np.stack(records),positive=masks[0],equal=np.stack(equal))
    write(r,dict(source=source(),tag=group,forecasts=sha(pr.seal("exam")),outcomes=sha(truth.seal("exam")),
                     data=sha(f),columns=RECORD))


def summary():
    rows=[]
    vectors=[]
    for group in d.HELD:
        f,r=output(group)
        q=read(r)
        assert q==dict(source=source(),tag=group,forecasts=sha(pr.seal("exam")),outcomes=sha(truth.seal("exam")),
                     data=sha(f),columns=list(RECORD))
        data=load(f)
        v=data["metrics"]
        positive=data["positive"]
        equal=data["equal"]
        assert v.shape==(6,15,3,512,len(RECORD))
        vectors.append(v[:,:,2,positive,:len(CORE)])
        for j,level in enumerate(LEVELS):
            for k,mode in enumerate(ORDER):
                for i,cut in enumerate(PHASE):
                    point=v[j,k,i]
                    for s,mask in (("positive",positive),("null",~positive)):
                        rows.append(dict(group=group,program=K[group],case=level,model=mode,cut=cut,
                            subset=s,parents=int(mask.sum()),same=int((equal[j,i]&mask).sum()),
                              **dict(zip(RECORD,point[mask].mean(0),strict=True))))
    kept=np.stack(vectors)
    assert kept.shape==(8,6,15,448,9)
    means=[]
    tests=[]
    effects=[]
    baseline=ORDER.index("arrival")
    competitor=ORDER.index("inside")
    for j,condition in enumerate(LEVELS):
        cells=[x for x in rows if x["case"]==condition]
        assert len(cells)==720
        export(BASE/f"arrival_{condition}.csv",cells)
        for k,mode in enumerate(ORDER):
            for i,cut in enumerate(PHASE):
                for subset in ("positive","null"):
                    group=[x for x in cells if x["model"]==mode and x["cut"]==cut and x["subset"]==subset]
                    assert len(group)==8
                    vals={name:np.mean([r[name]for r in group])for name in RECORD}
                    if cut=="reverse"and subset=="positive":
                        np.testing.assert_allclose([vals[x]for x in CORE],kept[:,j,k].mean((0,1)),atol=2.e-11)
                    means.append(dict(case=condition,model=mode,cut=cut,subset=subset,
                              parents=sum(r["parents"] for r in group),same=sum(r["same"]for r in group),**vals))
            if k!=baseline:
                for a,name in enumerate(CORE):
                    delta=kept[:,j,baseline,:,a]-kept[:,j,k,:,a]
                    tests.append(dict(case=condition,other=mode,measure=name,**old.stats(list(delta),756)))
    difference=kept[:,:,baseline]-kept[:,:,competitor]
    design=np.array([[-1,1,0,0,0,0],[-1,0,1,0,0,0],[1,-1,-1,1,0,0],[-1,0,0,0,1,0],[-1,0,0,0,0,1]])
    for action,axes in zip(EXTRA,design,strict=True):
        variation=np.einsum("p,bpnr->bnr",axes,difference)
        for a,name in enumerate(CORE):
            effects.append(dict(factor=action,measure=name,**old.stats(list(variation[:,:,a]),45)))
    assert len(tests)==756 and len(effects)==45 and len(means)==540
    export(BASE/"arrival_means.csv",means)
    export(BASE/"arrival_tests.csv",tests)
    export(BASE/"arrival_factors.csv",effects)
    write(FINAL,dict(source=source(),groups={k:sha(output(k)[1])for k in d.HELD},
        rule=sha(truth.permit("exam")),truth=sha(truth.seal("exam")),rows=len(rows),
        positive=3584,zero=512,primary=756,factor=45))
    print("paired",len(rows),len(tests),len(effects),flush=True)


def pilot():
    pr.prev.setup()
    tag=pr.PILOT
    label=truth.get(tag)
    plant=d.get(tag,True)
    stats={}
    for m in ("arrival","single","gru","pair","original"):
        actors={s:pr.get_model(m,s,True)for s in SEEDS}
        sample=pr.expand(pr.compute(tag,m,actors)[0])
        count=0
        for phase in range(3):
            x={k:q[phase]for k,q in sample.items()}
            y={k:q[phase]for k,q in label.items()}
            v=ledger(x,y,plant)
            assert v.shape==(64,len(RECORD))
            check=control.effect(label,x["picked"],phase)[0]
            np.testing.assert_allclose(v[:,[RECORD.index(k)for k in control.CORE]],check,atol=1.e-11)
            count+=len(v)
        stats[m]=count
    fake=np.arange(512)[None,None,None,:,None]+np.zeros((6,15,3,512,9))
    assert fake[:,:,2,np.arange(512)<448,:].shape==(6,15,448,9)
    write(PILOT,dict(comparisons=stats,source=source(),supervision=sha(truth.files(tag)[1])))
    print(stats,flush=True)


def graph(dry=False):
    inputs=[] if dry else [truth.seal("exam"),pr.seal("exam"),PILOT]
    for k in d.HELD:
        yield job(k,["arrival_score39.py","group",k],output(k),sources=STATIC,inputs=inputs)
    yield job("summary",["arrival_score39.py","summary"],[BASE/("arrival_"+q+".csv")for q in
              (*LEVELS,"means","tests","factors")]+[FINAL],deps=d.HELD,sources=STATIC,inputs=inputs)


if __name__=="__main__":
    what=sys.argv[1]
    if what=="pilot":
        pilot()
    elif what=="queue":
        assert read(PILOT)["source"]==source()
        run("arrivalscore",graph(),dict(cpu=4,gpu=1),check="--check"in sys.argv)
    elif what=="group":
        compute(sys.argv[2])
    elif what=="summary":
        summary()
    else:
        assert what=="test"and len(dict(graph(True)))==9
