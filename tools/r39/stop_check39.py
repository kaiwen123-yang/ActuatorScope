"""Readback and time isolation for B13. No new data or model fitting."""
import argparse
import json
from pathlib import Path

import numpy as np
from stop_fit39 import (NAMES, BASE, CUTS, SIZE, shared, run, split, inputs, unpack,
                        sample, features, TICKS)
from stop_score39 import read, packed, emit, summary, aggregate


def verify(folder, work, score, supplement, other, dest):
    ds = unpack(folder)
    lib = shared(work/"kernel.so")
    params=[json.loads(x) for x in (work/"stop_parameters.jsonl").read_text().splitlines()]
    keys, x, q1, blind=read(work)
    with np.load(work/"score_only.npz",allow_pickle=False) as data:
        labels=data["end"]
    assert len(params)==81 and sum(p["tries"] for p in params)==9*(512*8+1)
    duplicate=0
    gaps=[]
    for key in keys:
        info,block=ds[tuple(key),"steps"]
        _,sin=ds[tuple(key),"sin_sin"]
        ix=1+np.flatnonzero(np.diff(block[:,1]))
        stamps=block[ix[:3],0]
        # Prefix, hardware-equivalent state and both pre-cut mass estimates.
        for h in (0,19):
            changed=block.copy()
            changed[ix[2]:,1:]+=3.
            a=inputs(info,block,sin,h,stamps)
            b=inputs(info,changed,sin,h,stamps)
            for v,w in zip((a[0][0],a[1],a[2]),(b[0][0],b[1],b[2])):
                np.testing.assert_array_equal(v,w)
            grid,obs=sample(block,h)
            for c,t in enumerate(CUTS):
                new=obs.copy()
                new[grid>=stamps[2]+t*.001-1e-10,1:]-=.3
                alt=features(info,grid,new,stamps[2],h,t)
                np.testing.assert_array_equal(a[0][c],alt)
        g=block[:,0]
        gaps.append(abs(np.median(np.interp(stamps[2]+TICKS[41:49],g,block[:,2]))-
                        labels[len(gaps)]))
        for h in range(20):
            ck,obs=sample(block,h)
            times=obs[ck<stamps[2]-1e-10,0]
            duplicate+=int((np.diff(times)==0).sum())
    print("Causal checks passed, repeated polls",duplicate,
          "tail label window differences (mrad)",np.percentile(gaps,[50,90,100])*1000)
    # A zero gravity, zero offset-error equilibrium and an analytically
    # sticking case. Verify both direction symmetries in the numerical kernel.
    a=np.zeros((3,SIZE))
    a[:,:6]=[.1,0,100,7.5,0,1]
    a[:,6:10]=[0,.75,.75,0]
    a[:,8]+=[0.,.1,-.1]
    for code in range(9):
        q=run(lib,a,code,BASE)
        np.testing.assert_allclose(q[0],.75,atol=1e-11)
        np.testing.assert_allclose(q[1]+q[2],1.5,rtol=0.,atol=1e-9)
    a[:,8]=.751
    np.testing.assert_allclose(run(lib,a,8,BASE),.751,atol=1e-12)
    import csv
    def rows(f):
        with f.open() as stream:
            return list(csv.DictReader(stream))
    a=rows(score/"stop_scores.csv")
    case=rows(score/"stop_by_case.csv")
    assert len(a)==450 and len(case)==3240
    assert len(rows(supplement/"stop_rising.csv"))==1080
    assert len(rows(supplement/"stop_linear.csv"))==720
    signs=rows(supplement/"stop_sign.csv")
    assert len(signs)==60
    print("reverse sign count",sum(int(u["opposite_phases"])==20 for u in signs))
    for d in a:
        if d["split"]=="reference" or d["init"]!="path" or int(d["step_us"])!=1000 or int(d["cut_ms"]):
            continue
        sub=[r for r in case if all(r[j]==d[j] for j in ("split","method","mass"))]
        assert len({(r["mass_g"],r["length_cm"],r["kp"]) for r in sub})==60
        err=np.array([float(v["abs_mrad"]) for v in sub])
        np.testing.assert_allclose([np.median(err),err.mean(),np.percentile(err,90)],
                                  [float(d[k]) for k in ("median_mrad","mean_mrad","p90_mrad")])
    # Recreate primary scored forecasts from the public equations.
    for p in params:
        k=NAMES.index(p["method"])
        train,test=next((i,j) for name,h,i,j in split(keys) if name==p["split"] and h==p["hold"])
        assert not set(train)&set(test)
        z=packed(x,keys,blind,1,0,test)
        q=run(lib,z,k,np.array(p["params"])).reshape(len(test),20,49)
        err=aggregate(abs(np.median(q[:,:,41:49],axis=2)-labels[test,None]))*1000
        ref=[float(v["abs_mrad"]) for v in case if v["split"]==p["split"] and v["method"]==p["method"]
             and v["mass"]=="prefix" and float(v["mass_g" if p["split"]=="load" else "kp"])==
             (round(p["hold"]*1000) if p["split"]=="load" else p["hold"])]
        np.testing.assert_allclose(err,ref,rtol=1e-8,atol=1e-9)
    dest.mkdir(parents=True,exist_ok=True)
    assert len(rows(other/"out/stop_scores.csv"))==450
    par2=[json.loads(x) for x in (other/"fit/stop_parameters.jsonl").read_text().splitlines()]
    assert len(par2)==81
    with (dest/"stop_fits.json").open("x") as f:
        json.dump({"3913":params,"4913":par2},f,indent=1,allow_nan=False)
        f.write("\n")
    print("verified 81 primary conditions, 2 seeds, 540 records per split and information level")


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    for k in ("folder","work","score","supplement","other","dest"):
        cli.add_argument(k,type=Path)
    assert __debug__
    a=cli.parse_args()
    verify(**vars(a))
