"""Two independent formulations of the locked M intervention scores, plus the frozen AK windows."""
import sys
from collections import defaultdict
import numpy as np
from core38 import D,SEEDS,SPEC,SRC,DOC,read,load,save,write,sha,signed
from closed38 import export
import program_report38 as audit
import program_score38 as u
import memory_predict38 as pred
from memory_predict38 import TEST,S,M,MODELS,TASKS,KINDS,OLD,LOCK,real,profile,HELD
from memory_data38 import data,paths
from program_score38 import KEYS,FACTORS

TABLES=("memory_prediction","memory_primary","memory_old","memory_interaction",
        "memory_force","memory_zero","memory_seeds","memory_energy")


def reference(tag):
    assert tag in TEST and read(LOCK)["conditions"]==768
    views=data(tag)
    labels=data(tag,True)
    result=[]
    for i,kind in enumerate(KINDS):
        v,h=profile(views,i),profile(labels,i)
        y=u.data.branch(kind,h["z"],v["cmd"],h["x"],v["open"])
        path=np.stack([u.execute(kind,v,h,law,np.zeros((1024,50)),0,u.start(v,h))[0]for law in HELD],1)
        result.append(dict(truth=y,sequence=path[...,:7],grid=path[...,7:]))
    f=S/f"actual_{tag}.npz"
    save(f,**{k:np.stack([x[k]for x in result])for k in result[0]})
    write(f.with_suffix(".json"),dict(lock=sha(LOCK),sha=sha(f),source=sha(__file__),
           gold=sha(paths(tag)[1]),view=sha(paths(tag)[0])))
    print("verified",tag,flush=True)


def checked(m,s,tag):
    v=pred.receipt(m,s)
    assert read(LOCK)["files"][v.stem]==sha(v)
    p=pred.output(m,s,tag)
    assert read(v)["files"][tag][0]==sha(p)
    return load(p)


def score():
    summary,main,old,mechanism,force,zero,seeds,energy=[[]for _ in TABLES]
    worst=0.
    for tag in TEST:
        v,h=data(tag),data(tag,True)
        f=S/f"actual_{tag}.npz"
        assert read(f.with_suffix(".json"))==dict(lock=sha(LOCK),sha=sha(f),source=sha(__file__),
           gold=sha(paths(tag)[1]),view=sha(paths(tag)[0]))
        truth=load(f)
        store=defaultdict(list)
        independent=defaultdict(list)
        for m,s in TASKS:
            a=checked(m,s,tag)
            for idx,kind in enumerate(KINDS):
                one=profile(a,idx)
                target=profile(truth,idx)
                z=h["z"][idx]
                ref=v["ref"][idx].astype("d")
                ext=np.where(z[:,16]<SPEC[tag][2],z[:,23],0.)
                vals=u.measures(one,target["truth"],target,ref,ext)
                vals["incorrect_sign"]=1.-vals["external_sign"]
                if idx:
                    actual=target["truth"].astype("d")-truth["truth"][0].astype("d")
                    predicted=one["open"].astype("d")-a["open"][0].astype("d")
                    for key,col,unit in (("q_mrad",3,1.e3),("shaft_Nm",4,1.)):
                        vals["factor_"+key]=u.difference(predicted,actual,col,unit)
                        vals["zero_factor_"+key]=u.difference(0.*predicted,actual,col,unit)
                        vals["amplitude_factor_"+key]=u.difference(predicted,0.*actual,col,unit)
                assert all(np.isfinite(x).all()and x.shape==(512,)for x in vals.values())
                check=audit.calculate(tag,idx,m,s,a,truth,ref,z,energy)
                for k in check:
                    worst=max(worst,float(abs(check[k]-vals[k]).max()))
                assert worst<1.e-9
                store[kind,m].append(vals)
                independent[kind,m].append(check)
                seeds.append(dict(group=tag,profile=kind,method=m,seed=s,**{k:vals[k].mean()for k in KEYS}))
        columns=list(store[KINDS[-1],"memory"][0])
        columns.remove("incorrect_sign")
        for kind in KINDS:
            code=tag+"_"+kind
            def take(m,k,bank):
                return [a[k]for a in bank[kind,m]]
            def compare(m,k,size):
                opponent="memory"if m=="zero"else m
                other=k.replace("interaction_","zero_")if m=="zero"else k
                parts=lambda b:(take("memory",k,b),take(opponent,other,b))
                row=u.compare_case(code,m,k,*parts(store),size)
                assert audit.test_row(row,*parts(independent))<1.e-8
                row["memory"]=row.pop("drive")
                return row
            for m in MODELS:
                group=store[kind,m]
                assert len(group)==3
                row=dict(group=tag,profile=kind,method=m,parents=512,seeds=3)
                for k in columns:
                    row[k]=np.mean(take(m,k,store))if k in group[0]and (k!="external_sign"or tag in TEST[-2:])else ""
                summary.append(row)
                if m=="memory":
                    continue
                if m in OLD:
                    old.extend(compare(m,k,448)for k in KEYS)
                else:
                    main.extend(compare(m,k,1120)for k in KEYS)
                    if kind!=KINDS[0]:
                        mechanism.extend(compare(m,k,240)for k in FACTORS)
                    if tag in TEST[-2:]:
                        force.extend(compare(m,k,120)for k in ("external_changed_Nm","external_base_Nm","incorrect_sign"))
            if tag in TEST[3:6]:
                zero.extend(compare("zero","interaction_"+k,24)for k in ("q_mrad","shaft_Nm"))
        print(tag,len(summary),len(main),worst,flush=True)
    tables=(summary,main,old,mechanism,force,zero,seeds,energy)
    assert list(map(len,tables))==[256,1120,448,240,120,24,768,2688]
    hashes={}
    for name,rows in zip(TABLES,tables,strict=True):
        f=S/(name+".csv")
        export(f,rows)
        hashes[f.name]=sha(f)
    write(S/"scores.json",dict(rows=dict(zip(TABLES,map(len,tables))),lock=sha(LOCK),
        source=signed(__file__,audit.__file__,u.__file__),differences=1952,max_gap=worst,files=hashes))


def recorded():
    assert read(LOCK)["waves"]==48
    original={(m,s,w):checked(m,s,w)["sensor"]for m,s in TASKS for w in real.wave.WAVES}
    locks={}
    for j,w in enumerate(real.wave.WAVES):
        other=real.wave.WAVES[1-j]
        # Separate wave labels only for fitting the readout.
        train,y=real.inputs(other),real.targets(other)
        test=real.inputs(w)
        fitted={f"{m}_{s}":u.readout.calibrated(train,y,original[m,s,other],test,original[m,s,w],"live")
            for m,s in TASKS}
        q=M/"pred"/("calibrated_"+w+".npz")
        save(q,**fitted)
        locks[w]=sha(q)
    write(S/"ak_lock.json",dict(lock=sha(LOCK),files=locks,source=sha(__file__)))
    table=[]
    count=0
    for wave in real.wave.WAVES:
        q=M/"pred"/("calibrated_"+wave+".npz")
        assert sha(q)==locks[wave]
        fitted=load(q)
        y=real.targets(wave)
        count+=len(y)
        for m,s in TASKS:
            for mode,x in (("frozen",original[m,s,wave]),("live",fitted[f"{m}_{s}"])):
                real.measure(table,wave,m,s,mode,x,y)
                for i,r in enumerate(table[-3:]):
                    idx=slice(i*len(y)//3,(i+1)*len(y)//3)
                    err=(x[idx]-y[idx]).reshape(-1,3)
                    norm=np.linalg.norm(err,axis=0)/np.sqrt(len(err))
                    np.testing.assert_allclose(norm,[r["drive_mrad"]/1.e3,r["speed_rad_s"],r["current_A"]],
                                               atol=1.e-12,rtol=1.e-9)
    assert count==1164 and len(table)==288
    f=S/"memory_ak.csv"
    export(f,table)
    write(S/"recorded.json",dict(lock=sha(S/"ak_lock.json"),file=sha(f),records=6,windows=count,rows=len(table)))
    print("recorded",count,len(table))


if __name__=="__main__":
    arg=sys.argv[1]
    if arg=="score":
        score()
    elif arg=="recorded":
        recorded()
    else:
        reference(arg)
