"""Score held firmware and late force release after the matching forecasts are immutable."""
from pathlib import Path
import sys
from collections import defaultdict
import numpy as np
from core38 import D,DOC,SRC,read,write,sha,signed,load,save
from firmware38 import X,TAGS,PROFILES,ALL,PAIRS,open_loop,advance,begin,names,read_case
from firmware_predict38 import MODELS,ACTORS,STORE,SIG,file
from latent_score38 import compare
from score38 import measures
from predict38 import HELD
from closed38 import export
from queue38 import add,test

S=X/"tables"
MAIN=("point","neural","joint","gru","equal")
MEASURES=("q_mrad","shaft_Nm","feedback_q_mrad","feedback_shaft_Nm")


def actual(tag,profile):
    assert (tag,profile) in ALL
    assert read(SIG)["files"]==528 and read(SIG)["inputs"]==sha(S/"inputs.json")
    view=read_case(tag,profile)
    a=read_case(tag,profile,True)
    truth=open_loop(profile,a["z"],view["cmd"],a["x"],view["open"]).astype("f")
    n=len(truth)
    sequence=np.stack([advance(profile,view,a,0,np.zeros((n,50)),begin(view,a),law)[0]
                     for law in HELD],1)
    if profile=="release":
        known=load(S/f"{tag}_base.npz")
        np.testing.assert_array_equal(known["truth"][:,:,:4],truth[:,:,:4])
        np.testing.assert_array_equal(known["sequence"][:,:,:4],sequence[:,:,:4,:7])
        np.testing.assert_array_equal(known["truth"][::2],truth[::2])
        np.testing.assert_array_equal(known["sequence"][::2],sequence[::2,:,:,:7])
        assert not np.array_equal(known["truth"][1::2],truth[1::2])
    path=S/f"{tag}_{profile}.npz"
    save(path,truth=truth,sequence=sequence[...,:7],grid=sequence[...,7:])
    write(path.with_suffix(".json"),dict(source=sha(SIG),teacher=sha(names(tag,profile)[1]),sha=sha(path),
              cases=n,method=sha(__file__)))
    print(tag,profile,n,flush=True)


def score():
    lock=read(SIG)
    result,paired,changed,seeds=[],[],[],[]
    original={}
    for tag,profile in ALL:
        path=S/f"{tag}_{profile}.npz"
        meta=read(path.with_suffix(".json"))
        assert meta["source"]==sha(SIG) and meta["sha"]==sha(path) and meta["teacher"]==sha(names(tag,profile)[1])
        actual=load(path)
        parent=read_case(tag,profile,True)
        view=read_case(tag,profile)
        ext=np.where(parent["z"][:,16]<160,parent["z"][:,23],0.)
        data=defaultdict(list)
        group=f"{tag}_{profile}"
        for m,s in ACTORS:
            f=file(m,s,tag,profile)
            stamp=STORE/f"{m}_{s}.json"
            assert lock["actors"][stamp.stem]==sha(stamp) and read(stamp)["files"][f.name]==sha(f)
            values=measures(load(f),actual["truth"],actual,view["ref"].astype("d"),ext)
            assert all(np.isfinite(k).all()and k.shape==(512,)for k in values.values())
            data[m].append(values)
            seeds.append(dict(group=group,method=m,seed=s,**{k:values[k].mean()for k in MEASURES}))
        for m in MODELS:
            cells=data[m]
            row=dict(group=tag,profile=profile,method=m,parents=512,seeds=len(cells))
            for k in data["belief"][0]:
                if k in cells[0] and (k!="external_sign" or tag in ("xf_mix","xf_moment")):
                    row[k]=np.mean([q[k]for q in cells])
                else:
                    row[k]=""
            result.append(row)
        left=data["belief"]
        if profile=="base":
            original[tag]=left
        for metric in MEASURES:
            scores=[a[metric]for a in left]
            for other in MAIN:
                paired.append(compare(group,other,metric,scores,[a[metric]for a in data[other]],360))
            if profile!="base":
                changed.append(compare(group,"same_base",metric,scores,[a[metric]for a in original[tag]],56))
        print(group,len(paired),len(changed),flush=True)
    assert (len(result),len(paired),len(changed),len(seeds))==(198,360,56,594)
    for label,data in [("prediction",result),("comparisons",paired),("shift",changed),("seeds",seeds)]:
        export(S/("firmware_"+label+".csv"),data)


def graph():
    g={}
    jobs=[]
    shared=("firmware38.py","latent_data38.py","latent_predict38.py","latent_observer38.py",
            "latent_mechanics38.py","latent38.cu","latent_blind38.cu","predict38.py","plant38.py")
    for m,s in ACTORS:
        token=f"{m}_{s}"
        deps=["nforecast_"+token]
        key="xfpred_"+token
        files=[f"latent/shift/forecasts/{token}_{k}_{a}.npz" for k,a in PAIRS]
        add(g,key,["firmware_predict38.py",m,str(s)],files+[f"latent/shift/forecasts/{token}.json"],
            deps,gpu=7400,ram=4400,disk=150,sources=shared)
        jobs.append(key)
    add(g,"xf_lock",["firmware_predict38.py","lock"],["latent/shift/forecasts/locked.json"],
        jobs,ram=3300,sources=shared)
    targets=[]
    for tag,kind in ALL:
        key=f"xf_law_{tag}_{kind}"
        files=[f"latent/shift/tables/{tag}_{kind}.{s}"for s in ("npz","json")]
        deps=["xf_lock"]
        if kind=="release":
            deps.append(f"xf_law_{tag}_base")
        add(g,key,["firmware_score38.py",tag,kind],files,deps,cpu=3,ram=3500,disk=65,
            sources=(*shared,"firmware_predict38.py"))
        targets.append(key)
    paths=["latent/shift/tables/firmware_"+name+".csv"for name in ("prediction","comparisons","shift","seeds")]
    add(g,"xf_score",["firmware_score38.py","score"],paths,targets,ram=4900,
        sources=(*shared,"firmware_predict38.py","latent_score38.py","score38.py"))
    prior=read(DOC/"latent_forecast.json")
    print("forecast",len(g),test({**prior,**g})-test(prior))
    write(DOC/"firmware_forecast.json",g)


if __name__=="__main__":
    if sys.argv[1]=="graph":
        graph()
    elif sys.argv[1]=="score":
        score()
    else:
        actual(*sys.argv[1:])
