"""Observed versus masked comparisons and direct costs, at the true emitted-command level."""
from base39 import *
from scipy.stats import t as student
import probe_online39 as learner
from probe_online39 import screen,sim,ctrl,ROOT,KIND,TAGS
from probe_data39 import view, AMPLITUDE
from loop39 import C
from program_predict38 import profile

R=ROOT/"summary"
R.mkdir(exist_ok=True)
MEASURES=("qualified_mrad","gain_mrad","bad")
OUTPUTS=("probe_cells","probe_comparisons","probe_evidence","probe_delays","probe_changes")


def choose(record,rule):
    x=record["delta"]
    n=x.shape[0]
    d=x.reshape(-1,17,9)
    p=record["risk"].reshape(-1,17)
    usable=ctrl.permission(d,p,rule)
    score=np.where(usable,d[:,:,0],-np.inf)
    score[:,0]=0.
    choices=score.argmax(1).reshape(n,2,5,2)
    np.testing.assert_array_equal(choices[:,0,:,0],choices[:,1,:,0])
    return choices


def selected(values,action,suffix):
    n=len(action)
    row=np.arange(n)[:,None]
    arm=np.arange(2)[None]
    return values[row,arm,action[:,None],suffix]


def stats(act,pre,truth,chosen,read):
    n=len(act)
    ix=np.arange(n)[:,None],np.arange(2)[None],act[:,None],read
    suffix=chosen[ix]
    baseline=truth["cost"][:,:,0,0]
    result=selected(truth["cost"],act,suffix)
    gain=baseline[...,0]-result[...,0]
    charge=result[...,1:]-baseline[...,1:]
    bad=(charge>1.e-7).any(-1)
    log=selected(truth["commands"],act,suffix)
    active=(abs(log-truth["commands"][:,:,0,0])>1.e-7).any(-1)
    cost=truth["cost"][ix[:3]]
    best=np.max(np.where(((cost[...,1:]-baseline[:,:,None,1:])<=1.e-7).all(-1),
           baseline[:,:,0,None]-cost[...,0],0.),-1)
    # Positive part permits the reference as an additional offline fallback.
    cap=np.maximum(best,0.)
    charged=np.where(bad,0.,gain)
    assert (cap+1.e-8>=charged).all()
    q=truth["posterior"][ix[:3]]
    risk=np.minimum(q,1.-q)
    before=truth["prefix"][ix[:3]+(0,)]
    after=selected(truth["suffix"],act,suffix)
    outputs=dict(qualified_mrad=charged.mean(1),gain_mrad=gain.mean(1),bad=bad.any(1),
       triggered=(act>0),amplitude_mrad=1000.*abs(AMPLITUDE[act]),changed=active.any(1),
       pulse_cost_mrad=(before-truth["prefix"][:,:,0,0]).mean(1),
       after_gain_mrad=(truth["suffix"][:,:,0,0]-after).mean(1),
       harm=(gain< -1.e-7).any(1),big=(charge>.01).any((1,2)),cap_mrad=cap.mean(1),
       different_choice=(chosen[ix[:3]+(0,)]!=chosen[ix[:3]+(1,)]).any(1),
       ambiguity4=risk[:,:,-1].mean(1),estimated_information=(pre["bit"]-pre["none"])[np.arange(n),act])
    return {k:v.astype(float)for k,v in outputs.items()}


def compare(a):
    assert a.ndim==1 and a.size>1
    w=student.ppf(1.-.025/480,a.size-1)*a.std(ddof=1)/np.sqrt(a.size)
    return dict(n=a.size,difference=a.mean(),low=a.mean()-w,high=a.mean()+w,family=480)


def evaluate(tag,kind,pre,truth,choices,labels):
    n=len(truth["posterior"])
    tables=[[]for _ in OUTPUTS]
    cells,pairs,evidence,delays,changes=tables
    for i,name in enumerate(screen.RULES):
        j=pre["chosen"][:,i]
        p=truth["posterior"][np.arange(n)[:,None],np.arange(2)[None],j[:,None]]
        error=np.minimum(p,1.-p)
        if tag in ("probe_stationary","probe_late"):
            assert (error==.5).all()
        for count in (0,1,2,4):
            z=error[:,:,count].mean(1)
            evidence.append(dict(group=tag,program=kind,prefix=name,packets=count,n=n,
                teacher_error=z.mean(),teacher_certain=(z<.05).mean(),probe=(j>0).mean(),
                expected_error=(1.-pre["proxy"][np.arange(n),j]).mean() if count==4 else ""))
    for label,code in labels.items():
        choice=choose(choices,code)
        group=dict(group=tag,program=kind,rule=label,applied=code)
        allrows={}
        for j,name in enumerate(screen.RULES):
            act=pre["chosen"][:,j]
            for read in (0,1):
                a=stats(act,pre,truth,choice,read)
                allrows[name,read]=a
                cells.append(dict(**group,prefix=name,observed=read,parents=n,**{k:x.mean()for k,x in a.items()}))
                for lag in (0,4):
                    use=truth["delay"]==lag
                    if use.any():
                        delays.append(dict(**group,prefix=name,observed=read,lag=lag,n=int(use.sum()),
                                  **{k:x[use].mean()for k,x in a.items()}))
            a,b=allrows[name,1],allrows[name,0]
            use=act>0
            changes.append(dict(**group,prefix=name,n=n,probed=int(use.sum()),altered=int(a["different_choice"].sum()),
              qualified_information_mrad=(a["qualified_mrad"]-b["qualified_mrad"]).mean(),
              gain_information_mrad=(a["gain_mrad"]-b["gain_mrad"]).mean(),bad_difference=(a["bad"]-b["bad"]).mean(),
              conditional_gain_mrad=a["gain_mrad"][use].mean()if use.any()else ""))
        for rival in ("natural","reverse","separation","direct","interaction"):
            for metric in MEASURES:
                d=allrows["active",1][metric]-allrows[rival if rival!="interaction"else "natural",1][metric]
                if rival=="interaction":
                    d=d-(allrows["active",0][metric]-allrows["natural",0][metric])
                if not allrows["active",1]["triggered"].any()and rival in ("natural","reverse","interaction"):
                    assert not d.any()
                pairs.append(dict(**group,comparison=rival,metric=metric,**compare(d)))
    return tables


def outputs():
    return [R/(k+".csv")for k in OUTPUTS]+[R/"probe_check.json"]


def report():
    locked=read(learner.DECISION/"locked.json")
    assert sha(C/"selected.json")==read(C/"review.json")["choice"]
    labels=dict(native="native",selected=read(C/"selected.json")["rule"])
    tables=[[]for _ in OUTPUTS]
    for tag in TAGS:
        for k in KIND:
            pre=screen.fetch(tag,k)
            y,r=sim.targets(tag,k)
            assert sha(y)==read(r)["sha"] and read(r)["locked"]==sha(screen.SCREEN/"locked.json")
            a=learner.file(tag,k)
            meta=a.with_suffix(".json")
            assert sha(meta)==locked["files"][meta.name] and sha(a)==read(meta)["sha"]
            values=evaluate(tag,k,pre,load(y),load(a),labels)
            for dest,rows in zip(tables,values,strict=True):
                dest.extend(rows)
    counts=list(map(len,tables))
    assert counts==[576,480,576,1152,288],counts
    for f,x in zip(outputs()[:-1],tables,strict=True):
        export(f,x)
    write(outputs()[-1],dict(n=4096,arms=16384,counts=counts,choices=labels,approval=read(C/"review.json")["both"],
         first=sha(screen.SCREEN/"locked.json"),second=sha(learner.DECISION/"locked.json"),
         sha={f.name:sha(f)for f in outputs()[:-1]}))
    print(counts,flush=True)


def pilot():
    tag=learner.PILOT
    x,h=[profile(view(tag,gold),1)for gold in (False,True)]
    learner.fc.setup()
    net=learner.fc.network("joint",6101,True)
    pre=screen.screen(net,x)
    actual=sim.reference(x,h,"unknown","load")
    decisions=learner.options(net,x,pre["nominal"],actual["observed"])
    rows=evaluate(tag,"unknown",pre,actual,decisions,dict(native="native",selected="strict15"))
    assert len(rows[0])==36 and len(rows[1])==30
    print("pilot",list(map(len,rows)),flush=True)


if __name__=="__main__":
    pilot()if "pilot"in sys.argv else report()
