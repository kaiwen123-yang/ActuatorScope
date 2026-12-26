"""Post-lock physics and predeclared paired tests for the latent observer."""
from collections import defaultdict,Counter
import sys
import numpy as np
from scipy.stats import t
from core38 import SRC,DOC,SPEC,read,load,write,save,sha,checked,signed,raw,SEEDS
from latent_data38 import N,FORECAST
from latent_predict38 import STORE,SCORE,PAIRS,MODELS,SIG,file,FRESH
import plant38
import laws37
from predict38 import HELD
from score38 import measures,MEASURES,POLICY
from closed38 import export
from queue38 import add,test

BENCH=("point","nodiff","neural","history","signals","joint","gru","equal")
FORCE=(*BENCH[:-1],"direct")
ACT=("effect_q_mrad","effect_shaft_Nm","current_A")
SPECIAL=("external_changed_Nm","external_base_Nm","incorrect_sign")
OUT=("latent_prediction","latent_primary","latent_more","latent_zero","latent_force",
     "latent_reliability","latent_age","latent_seeds")


def reference(tag):
    assert tag in FORECAST and read(SIG)["files"]==536
    spec=read(SIG)
    assert spec["laws"]==[list(l)for l in HELD]
    actual=simulate(tag)
    path=SCORE/(tag+".npz")
    save(path,**actual)
    write(path.with_suffix(".json"),dict(lock=sha(SIG),code=signed(__file__,plant38.__file__,laws37.__file__),
            sha=sha(path),target=sha(raw(tag,"teacher")),inputs=sha(raw(tag))))
    print(tag,len(actual["sequence"]),len(HELD),50,flush=True)


def simulate(tag):
    assert (tag=="ordinary" or (tag in FORECAST and read(SIG)["files"]==536))
    v=checked(tag,fields=("cmd","packet","ref"))
    h=checked(tag,"teacher",("x","z","noise"))
    n,k,L=len(v["cmd"]),len(HELD),SPEC[tag][2]
    y=v["packet"][:,-1]
    angle=v["cmd"][:,-1]
    sequences=[]
    grids=[]
    # One closed-loop integration per law. Commands depend only on its own received packets.
    for law in HELD:
        past,packet,prev,mem=h["x"].copy(),y.copy(),angle.copy(),np.zeros(n)
        ticks=[]
        loads=[]
        for j in range(50):
            now,mem=laws37.reference_action(law,packet,v["ref"][:,j].astype("d"),mem,prev)
            past,obs,cost=plant38.simulate(h["z"],now[:,None],past,prev,L+j,4,True)
            ticks.append(np.column_stack([now,obs[:,0,:6]]))
            loads.append(cost[:,0,:])
            packet=plant38.ref.receive(obs[:,0],h["noise"][:,j])
            prev=now
        sequences.append(np.stack(ticks,1))
        grids.append(np.stack(loads,1))
    return dict(sequence=np.stack(sequences,1),grid=np.stack(grids,1))


def verify_reference():
    from core38 import D
    ref=load(D/"results/actual_ordinary.npz")
    result=simulate("ordinary")
    for key,v in result.items():
        np.testing.assert_array_equal(ref[key],v)
    for value in (-.1,0.,.1):
        current=np.zeros(1024)
        counter=np.arange(1024)%2+value
        row=compare("ordinary","test","synthetic",[current]*3,[counter]*3,256)
        np.testing.assert_allclose(row["gain"],.5+value)
        assert row["low"]<row["gain"]<row["high"]
    print("verified trajectories",result["sequence"].shape,flush=True)


def compare(tag,m,name,ia,ib,family):
    # Physical cloud has no trained seed. One reference is broadcast within the same parent.
    a,b=np.stack(ia),np.stack(ib)
    delta=b-a
    x=delta.mean(0)
    n=len(x)
    half=t.ppf(1.-.025/family,n-1)*x.std(ddof=1)/np.sqrt(n)
    s=delta.mean(1)
    return dict(group=tag,reference=m,metric=name,parents=n,family=family,
        belief=a.mean(),other=b.mean(),gain=x.mean(),low=x.mean()-half,high=x.mean()+half,
        positive=int(x.mean()>half),negative=int(x.mean() < -half),
        wins=int((x>1.e-9).sum()),losses=int((x< -1.e-9).sum()),
        worst_5pct=np.sort(x)[:int(np.ceil(n*.05))].mean(),seed1=s[0],seed2=s[1],seed3=s[2])


def calibration(tag,m,seed,p,z,ext):
    j=np.where(z[:,16]<SPEC[tag][2],z[:,15],z[:,0])
    true=(j>=.0105).astype(int)+2*(ext>0)+4*(ext<0)
    np.testing.assert_allclose(p.sum(1),1.,atol=2.e-6)
    assert p.min()>=0. and np.isfinite(p).all()
    correct=p.argmax(1)==true
    one=np.eye(6)[true]
    scores=(p*one).sum(1)
    rows=[]
    for typ,c,y in (("largest",p.max(1),correct),("external",p[:,2:].sum(1),abs(ext)>0)):
        idx=np.clip((10*c).astype(int),0,9)
        for bin_ in range(10):
            where=idx==bin_
            if where.any():
                rows.append(dict(group=tag,model=m,seed=seed,kind=typ,bin=bin_,n=int(where.sum()),
                    predicted=float(c[where].mean()),actual=float(y[where].mean())))
    return rows,dict(cross_entropy=-np.log(np.maximum(scores,1.e-12)).mean(),
                     brier=np.square(one-p).sum(1).mean(),class_rate=correct.mean())


def assess():
    locked=read(SIG)
    assert len(locked["predictors"])==67
    totals,primary,more,zero,force,reliable,age,seeds=[[]for _ in OUT]
    for tag in FORECAST:
        h=checked(tag,"teacher",("z","truth"))
        x=checked(tag,fields=("ref",))["ref"].astype("d")
        f=SCORE/(tag+".npz")
        meta=read(f.with_suffix(".json"))
        assert meta["lock"]==sha(SIG) and meta["sha"]==sha(f)
        assert meta["target"]==sha(raw(tag,"teacher")) and meta["inputs"]==sha(raw(tag))
        actual=load(f)
        z=h["z"]
        ext=np.where(z[:,16]<SPEC[tag][2],z[:,23],0.)
        split=tag in ("np_external","np_external_mix")
        if split:
            assert np.all(ext[::2]==0.) and np.all(abs(ext[1::2])>=.04)
            seen=SPEC[tag][2]-z[1::2,16]
        vals=defaultdict(list)
        opt=defaultdict(list)
        for m,seed in PAIRS:
            receipt=STORE/f"{m}_{seed}.json"
            assert sha(receipt)==locked["predictors"][receipt.stem]
            pred=file(m,seed,tag)
            assert read(receipt)["files"][tag][0]==sha(pred)
            a=load(pred)
            metrics=measures(a,h["truth"],actual,x,ext)
            if split and "external_sign" in metrics:
                metrics["incorrect_sign"]=1.-metrics["external_sign"]
                e=a["external"].astype("d")
                for label,mask in (("1-2",seen<=2),("3-10",(seen>2)&(seen<=10)),("11-64",seen>10)):
                    assert mask.any()
                    age.append(dict(group=tag,model=m,seed=seed,seen=label,parents=int(mask.sum()),
                        changed_MAE_Nm=metrics["external_changed_Nm"][mask].mean(),
                        base_MAE_Nm=metrics["external_base_Nm"][mask].mean(),
                        sign_correct=metrics["external_sign"][mask].mean(),
                        predicted_abs_Nm=abs(e[1::2][mask]).mean(),actual_abs_Nm=abs(ext[1::2][mask]).mean()))
            if "class_mass" in a:
                bins,diagnostic=calibration(tag,m,seed,a["class_mass"].astype("d"),z,ext)
                reliable.extend(bins)
                opt[m].append(diagnostic)
            assert all(len(q)==SPEC[tag][1] and np.isfinite(q).all()for q in metrics.values())
            vals[m].append(metrics)
            seeds.append(dict(group=tag,method=m,seed=seed,**{k:metrics[k].mean() for k in (*MEASURES,*POLICY)}))
        take=lambda m,k:[r[k] for r in vals[m]]
        for m in MODELS:
            n=SPEC[tag][1]
            row=dict(group=tag,method=m,parents=n,seeds=len(vals[m]))
            for k in vals["belief"][0]:
                row[k]=np.mean(take(m,k)) if k in vals[m][0] and (k!="external_sign" or split) else ""
            if "incorrect_sign" not in row:
                row["incorrect_sign"]=""
            for k in ("cross_entropy","brier","class_rate"):
                row[k]=np.mean([d[k] for d in opt[m]]) if opt[m] else ""
            count=2*n*len(vals[m])
            swap=int(round(count*row["law_switch"]))
            bad=int(round(count*row["law_viol"]))
            assert 0<=bad<=swap<=count
            row.update(records=count,switches=swap,grid_increase=bad,conditional=bad/swap if swap else "")
            totals.append(row)
            if m=="belief":
                continue
            for k in (*MEASURES,*POLICY,*ACT):
                main=m in BENCH and k not in ACT
                tests=(256 if k in MEASURES else 192) if main else 1760
                (primary if main else more).append(compare(tag,m,k,take("belief",k),take(m,k),tests))
            if split and m in FORCE:
                for k in SPECIAL:
                    force.append(compare(tag,m,k,take("belief",k),take(m,k),48))
        if tag in ("np_move","np_long","np_inertia"):
            for k in ("q_mrad","shaft_Nm"):
                name="interaction_"+k
                zero.append(compare(tag,"zero",name,take("belief",name),take("belief","zero_"+k),6))
        print(tag,len(primary),len(more),len(force),flush=True)
    assert (len(totals),len(primary),len(more),len(zero),len(force),len(seeds))==(184,448,1312,6,48,536)
    for name,rows in zip(OUT,(totals,primary,more,zero,force,reliable,age,seeds),strict=True):
        assert all(list(v)==list(rows[0])for v in rows)
        export(SCORE/(name+".csv"),rows)


def graph():
    g={}
    files=("latent_data38.py","latent_observer38.py","latent38.cu","latent_mechanics38.py",
           "latent_blind38.cu","predict38.py","model38.py")
    add(g,"nforecast_pilot",["latent_predict38.py","pilot"],["latent/results/prediction_pilot.json"],
        ["n_targets"],gpu=4700,ram=3200,sources=files)
    deps=[]
    from latent_observer38 import METHODS
    from model38 import METHODS as EXISTING
    for name,seed in PAIRS:
        token=f"{name}_{seed}"
        key="nforecast_"+token
        req=["nforecast_pilot"]
        if name in FRESH:
            method=name if name in METHODS else "belief"
            req.append(f"nmodel_{method}_{seed}")
        elif name in EXISTING:
            req.append(f"train_{seed}_{EXISTING.index(name)}_{name}")
        add(g,key,["latent_predict38.py",name,str(seed)],
            [f"latent/pred/{token}_{tag}.npz"for tag in FORECAST]+[f"latent/pred/{token}.json"],
            req,gpu=7300,ram=4200,disk=160,sources=files)
        deps.append(key)
    add(g,"n_lock",["latent_predict38.py","lock"],["latent/pred/locked.json"],deps,
        ram=4200,sources=files)
    plants=[]
    for tag in FORECAST:
        k="n_law_"+tag
        add(g,k,["latent_score38.py",tag],[f"latent/results/{tag}.{s}"for s in ("json","npz")],
            ["n_lock"],cpu=2,ram=3800,disk=56,sources=(*files,"latent_predict38.py","plant38.py"))
        plants.append(k)
    add(g,"n_score",["latent_score38.py","score"],["latent/results/"+n+".csv" for n in OUT],
        plants,ram=4900,sources=(*files,"latent_predict38.py","score38.py"))
    root=read(DOC/"latent_train.json")
    print(len(g),test({**root,**g})-test(root))
    write(DOC/"latent_forecast.json",g)


if __name__=="__main__":
    name=sys.argv[1]
    if name=="graph":
        graph()
    elif name=="check":
        verify_reference()
    elif name=="score":
        assess()
    else:
        reference(name)
