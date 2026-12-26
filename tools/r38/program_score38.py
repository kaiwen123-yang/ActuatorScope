"""Independent scoring of matched program and load contrasts after locking all model predictions."""
from collections import defaultdict
from pathlib import Path
import sys
import numpy as np
from core38 import D,DOC,SRC,SEEDS,SPEC,signed,read,write,load,sha,save
import program_data38 as data
import program_predict38 as forecast
from program_data38 import U,S,TEST,KINDS,INITIAL
from program_observer38 import METHODS as NEW
from program_predict38 import PRE,JOBS,LOCK,METHODS,OLD,CHANGE,real,HELD
from latent_score38 import compare
from score38 import measures,MEASURES,POLICY
from closed38 import export
from queue38 import add,test
import real_calibrate38 as readout
import laws37

KEYS=(*MEASURES,*POLICY)
TABLES=("program_prediction","program_primary","program_old","program_override","program_interaction",
        "program_force","program_zero","program_seeds","program_law")
FACTORS=("factor_q_mrad","factor_shaft_Nm")


def execute(kind,v,h,law,offsets,start,initial):
    # A law is evaluated on its own actuator. The dev law has zero integral gain across calls.
    x,last,obs=initial
    memory=np.zeros(len(last))
    records,packets=[],[]
    length=v["cmd"].shape[1]
    for j in range(offsets.shape[1]):
        tick=start+j
        u,memory=laws37.reference_action(law,obs,v["ref"][:,tick].astype("d"),memory,last,offsets[:,j])
        assert (abs(u)<=.1500001).all() and (abs(u-last)<=law.slew+1.e-7).all()
        x,s,g,_=data.simulate(kind,h["z"],u[:,None],x,last,length+tick,4,True)
        records.append(np.column_stack([u,s[:,0,:6],g[:,0]]))
        last=u
        obs=data.basic.ref.receive(s[:,0],h["noise"][:,tick])
        packets.append(obs)
    return np.stack(records,1),np.stack(packets,1),(x,last,obs)


def start(v,h):
    return h["x"].copy(),v["cmd"][:,-1].copy(),v["packet"][:,-1].copy()


def reference(tag):
    assert tag in TEST and read(LOCK)["conditions"]==960
    views=data.data(tag)
    labels=data.data(tag,True)
    cases=[]
    for i,kind in enumerate(KINDS):
        v=forecast.profile(views,i)
        h=forecast.profile(labels,i)
        y=data.branch(kind,h["z"],v["cmd"],h["x"],v["open"])
        trace=np.stack([execute(kind,v,h,law,np.zeros((len(y),50)),0,start(v,h))[0]for law in HELD],1)
        cases.append(dict(truth=y,sequence=trace[...,:7],grid=trace[...,7:]))
    path=S/f"actual_{tag}.npz"
    save(path,**{k:np.stack([r[k]for r in cases])for k in cases[0]})
    write(path.with_suffix(".json"),dict(lock=sha(LOCK),sha=sha(path),program=sha(__file__),
          gold=sha(data.filenames(tag)[1]),visible=sha(data.filenames(tag)[0])))
    print(tag,len(cases),flush=True)


def difference(y,first,i,unit):
    e=unit*(y[...,i].astype("d")-first[...,i].astype("d"))
    d=e[:,1:]-e[:,:1]
    local=np.sqrt(np.mean(d*d,(1,2)))
    return local.reshape(-1,2).mean(1)


def compare_case(label,method,key,values,ref,family):
    row=compare(label,method,key,values,ref,family)
    row["drive"]=row.pop("belief")
    return row


def score():
    root=read(LOCK)
    assert len(root["files"])==30
    summary,main,former,overrides,program,force,zero,seeds,drive_obs=[[]for k in TABLES]
    for tag in TEST:
        v=data.data(tag)
        h=data.data(tag,True)
        path=S/f"actual_{tag}.npz"
        info=read(path.with_suffix(".json"))
        assert info["lock"]==sha(LOCK) and info["sha"]==sha(path) and info["program"]==sha(__file__)
        assert info["gold"]==sha(data.filenames(tag)[1]) and info["visible"]==sha(data.filenames(tag)[0])
        real_y=load(path)
        groups=defaultdict(list)
        external_test=tag in TEST[-2:]
        for m,s in JOBS:
            token=f"{m}_{s}"
            stamp=PRE/(token+".json")
            file=forecast.path(m,s,tag)
            assert sha(stamp)==root["files"][token] and sha(file)==read(stamp)["records"][tag][0]
            pred=load(file)
            for idx,kind in enumerate(KINDS):
                code=tag+"_"+kind
                a=forecast.profile(pred,idx)
                gold=forecast.profile(real_y,idx)
                z=h["z"][idx]
                ext=np.where(z[:,16]<SPEC[tag][2],z[:,23],0.)
                values=measures(a,gold["truth"],gold,v["ref"][idx].astype("d"),ext)
                if external_test:
                    values["incorrect_sign"]=1.-values["external_sign"]
                if idx:
                    for key,col,unit in (("q_mrad",3,1000.),("shaft_Nm",4,1.)):
                        true0=real_y["truth"][0]
                        guess0=pred["open"][0]
                        # Difference across the same mechanical history, before averaging the two arms.
                        effect=gold["truth"].astype("d")-true0.astype("d")
                        guess=a["open"].astype("d")-guess0.astype("d")
                        values["factor_"+key]=difference(guess,effect,col,unit)
                        values["zero_factor_"+key]=difference(0.*guess,effect,col,unit)
                        values["amplitude_factor_"+key]=difference(guess,0.*effect,col,unit)
                if "estimated" in a:
                    truth=np.broadcast_to(INITIAL,a["estimated"].shape).copy()
                    if idx:
                        truth[:,:6]=z[:,24:30]
                        truth[:,6]=1.
                    prob=a["estimated"][:,6]
                    delta=abs(a["estimated"][:,:6]-truth[:,:6]).mean(0)
                    drive_obs.append(dict(group=tag,profile=kind,method=m,seed=s,parents=512,
                         state_changed=idx!=0,probability=prob.mean(),
                         active_rate=float((prob>=.5).mean()),**dict(zip(forecast.model.PARAMETERS[:6],delta))))
                assert all(x.shape==(512,) and np.isfinite(x).all()for x in values.values())
                groups[m,kind].append(values)
                seeds.append(dict(group=tag,profile=kind,method=m,seed=s,
                       **{k:values[k].mean()for k in KEYS}))
        columns=list(groups["drive",KINDS[-1]][0])
        if "incorrect_sign" in columns:
            columns.remove("incorrect_sign")
        for kind in KINDS:
            code=tag+"_"+kind
            take=lambda m,k:[x[k]for x in groups[m,kind]]
            for m in METHODS:
                terms=groups[m,kind]
                entry=dict(group=tag,profile=kind,method=m,parents=512,seeds=len(terms))
                assert len(terms)==3
                for k in columns:
                    entry[k]=np.mean(take(m,k)) if k in terms[0] and (k!="external_sign"or external_test) else ""
                summary.append(entry)
                if m=="drive":
                    continue
                table,family=(main,1120)if m in NEW else (former,448)if m in OLD else (overrides,448)
                for k in KEYS:
                    table.append(compare_case(code,m,k,take("drive",k),take(m,k),family))
                if m in NEW and kind!="standard":
                    for k in FACTORS:
                        program.append(compare_case(code,m,k,take("drive",k),take(m,k),240))
                if m in NEW and external_test:
                    for k in ("external_changed_Nm","external_base_Nm","incorrect_sign"):
                        force.append(compare_case(code,m,k,take("drive",k),take(m,k),120))
            if tag in TEST[3:6]:
                for k in ("q_mrad","shaft_Nm"):
                    key="interaction_"+k
                    zero.append(compare_case(code,"zero",key,take("drive",key),take("drive","zero_"+k),24))
        print(tag,len(summary),len(main),len(program),len(force),flush=True)
    tables=(summary,main,former,overrides,program,force,zero,seeds,drive_obs)
    assert list(map(len,tables))==[320,1120,448,448,240,120,24,960,768]
    hashes={}
    for key,rows in zip(TABLES,tables,strict=True):
        assert all(list(row)==list(rows[0])for row in rows)
        f=S/(key+".csv")
        export(f,rows)
        hashes[f.name]=sha(f)
    write(S/"scores.json",dict(rows=dict(zip(TABLES,map(len,tables))),lock=sha(LOCK),tables=hashes,source=sha(__file__)))


def recorded():
    stamp=read(LOCK)
    assert stamp["real"]==60
    predictions={}
    for m,s in JOBS:
        token=f"{m}_{s}"
        f=PRE/f"{token}.json"
        assert sha(f)==stamp["files"][token]
        for wave in real.wave.WAVES:
            path=forecast.akfile(m,s,wave)
            assert read(f)["records"][wave][0]==sha(path)
            predictions[m,s,wave]=load(path)["sensor"]
    locked={}
    for j,wave in enumerate(real.wave.WAVES):
        other=real.wave.WAVES[1-j]
        licensed=real.targets(other)
        tx,query=real.inputs(other),real.inputs(wave)
        scores={f"{m}_{s}":readout.calibrated(tx,licensed,predictions[m,s,other],query,
             predictions[m,s,wave],"live")for m,s in JOBS}
        q=calibrated_path(wave)
        save(q,**scores)
        locked[wave]=sha(q)
    write(S/"recorded.json",dict(source=sha(LOCK),calibrated=locked))
    table=[]
    for wave in real.wave.WAVES:
        p=calibrated_path(wave)
        assert sha(p)==locked[wave]
        fitted=load(p)
        y=real.targets(wave)
        for m,s in JOBS:
            for mode,predictions0 in (("frozen",predictions[m,s,wave]),("live",fitted[f"{m}_{s}"])):
                real.measure(table,wave,m,s,mode,predictions0,y)
    assert len(table)==360
    export(S/"program_ak.csv",table)
    print("verified",len(table))


def calibrated_path(wave):
    return U/"records"/("calibrated_"+wave+".npz")


def graph():
    g={}
    shared=("program_data38.py","program_mechanics38.py","program_observer38.py","program_train38.py",
            "latent38.cu","horizon_train38.py","horizon_predict38.py","horizon_feedback38.py","latent_predict38.py")
    add(g,"up_predcheck",["program_predict38.py","pilot"],["program/results/prediction_pilot.json"],
          ["up_precision","durscore"],cpu=1,gpu=5300,ram=4600,sources=shared)
    for tag in TEST:
        add(g,"up_cache_"+tag,["program_predict38.py","prep",tag],
           ["program/pred/"+tag+".prior."+s for s in ("npz","json")],["up_predcheck"],gpu=4000,ram=4500,
           disk=120,sources=shared)
    keys=[]
    for m,s in JOBS:
        token=f"{m}_{s}"
        deps=["up_predcheck"]
        b=forecast.base(m)
        if m in OLD:
            deps+=["up_cache_"+tag for tag in TEST]
            deps.append(f"durfit_{b}_long_{s}")
        else:
            deps.append(f"up_fit_{b}_{s}")
        key="up_forecast_"+token
        files=[f"program/pred/{token}_{tag}.npz"for tag in TEST]+[f"program/pred/{token}.json"]+[
               f"program/records/{token}_{w}.npz"for w in real.wave.WAVES]
        add(g,key,["program_predict38.py",m,str(s)],files,deps,gpu=5600,ram=4300,disk=230,sources=shared)
        keys.append(key)
    add(g,"up_lock",["program_predict38.py","lock"],["program/pred/locked.json"],keys,ram=3600,sources=shared)
    more=(*shared,"program_predict38.py","score38.py","latent_score38.py","real_calibrate38.py")
    add(g,"up_recorded",["program_score38.py","recorded"],["program/records/calibrated_"+w+".npz"
            for w in real.wave.WAVES]+["program/results/recorded.json","program/results/program_ak.csv"],["up_lock"],
            ram=4000,disk=24,sources=more)
    for tag in TEST:
        add(g,"up_ref_"+tag,["program_score38.py",tag],
             ["program/results/actual_"+tag+"."+s for s in ("npz","json")],["up_lock"],cpu=3,ram=4900,disk=120,sources=more)
    add(g,"up_report",["program_score38.py","score"],["program/results/"+s+".csv"for s in TABLES]+[
         "program/results/scores.json"],["up_ref_"+tag for tag in TEST],ram=7100, disk=60,sources=more)
    old=read(DOC/"program_training.json")
    print(len(g),test({**old,**g})-test(old))
    write(DOC/"program_forecast.json",g)


if __name__=="__main__":
    op=sys.argv[1]
    if op=="graph":
        graph()
    elif op=="score":
        score()
    elif op=="recorded":
        recorded()
    else:
        reference(op)
