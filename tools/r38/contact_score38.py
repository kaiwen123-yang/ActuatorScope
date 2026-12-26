"""Independent cross-day audit after a complete prediction lock. No new motion or device operations."""
import csv
from collections import defaultdict
import hashlib
import sys
import numpy as np
from core38 import read,load,write,sha,signed,SEEDS
import contact_bag38 as bag
import contact_fit38 as model
from contact_fit38 import TRAIN,DEV,MODES,METHODS,SEAL,ROOT,P,C,SAMPLE,FLOOR,view,measured,external,grid
from closed38 import export
from after38 import wait_stage

CONDITIONS=("whole","common","before","first40","middle60","last100","early","powered","cover_early")
TABLES=("contact_scores","contact_phases","contact_summary","contact_coverage","contact_overlap")


def provenance():
    return {**model.source(),**signed(__file__)}


def table(f):
    with f.open()as h:
        return list(csv.DictReader(h))


def check():
    assert len(TRAIN)==17 and len(DEV)==38
    meta=read(ROOT/"contact_checked.json")
    assert meta["version"]==bag.source() and meta["records"]==55
    counts=read(ROOT/"contact_clock.json")
    assert counts["input"]==sha(ROOT/"contact_checked.json")
    repeats={}
    used={}
    for key in (*TRAIN,*DEV):
        v=measured(key)
        fingerprint=hashlib.sha256(v["joint"][:,np.r_[:6,12:18]].astype("<f8").tobytes()).hexdigest()
        if fingerprint in used:
            repeats[key]=used[fingerprint]
        else:
            used[fingerprint]=key
        assert meta["input_sha256"][key]==read(bag.file(key).with_suffix(".json"))["input"]
    assert not any(k in TRAIN for k in repeats),repeats
    return repeats


def fingerprint(x):
    fields=np.column_stack([x["position"][:,:48],x["effort"][:,:48]]).astype("<f4")
    return {hashlib.sha256(a.tobytes()).digest() for a in fields[x["joint_ok"]]}


def cross():
    rows=[]
    fitsets={}
    for mode in MODES:
        fitsets[mode]=set()
        for k in TRAIN:
            fitsets[mode]|=fingerprint(view(measured(k),mode))
    for mode in MODES:
        for k in DEV:
            seen=fingerprint(view(measured(k),mode))
            rows.append(dict(record=k,mode=mode,observed=len(seen),
                      equal_fast=len(seen&fitsets["fast"]),equal_grid50=len(seen&fitsets["grid50"]),
                      train_fast=len(fitsets["fast"]),train_grid50=len(fitsets["grid50"])))
    return rows


def onset(y,valid,index):
    high=(y>=FLOOR)&valid
    if len(y)<6:
        return -1
    run=np.convolve(high.astype(int),np.ones(6,dtype=int),mode="valid")
    positions=np.flatnonzero((run==6)&(index[5:]>index[:-5]))
    return int(positions[0])if positions.size else -1


def alarms(value,step,valid,origin):
    q=np.arange(len(value))*step
    high=(value>=FLOOR)&valid[q]
    decision=high[1:]&high[:-1]
    prior=q[1:]<origin if origin>=0 else np.ones(len(q)-1,bool)
    hit=(q[:-1]>=origin)&(q[1:]<origin+100)&(origin>=0)
    candidates=np.flatnonzero(decision&hit)
    delay=(q[1:][candidates[0]]-origin)*2 if len(candidates)else ""
    return dict(false_before=int((decision&prior).any()),early_hit=int(bool(len(candidates)))if origin>=0 else "",
                detection_ms=delay)


def zones(valid,common,origin,first_zero):
    ids=np.arange(len(valid))
    offset=2*(ids-origin)
    inside=lambda a,b:(offset>=a)&(offset<b)&(origin>=0)
    early=inside(0,200)
    masks=dict(whole=valid,common=common,before=inside(-200,0),first40=inside(0,40),
        middle60=inside(40,100),last100=inside(100,200),early=early,
        powered=early&(ids<first_zero),cover_early=early&common)
    return {k:v&valid for k,v in masks.items()}


def quantify(est,target,take):
    if not take.any():
        return dict(ticks=0,rmse_N="",mean_error_N="",mae_N="",peak_error_N="",predicted_peak_N="",peak_N="")
    pred,y=est[take],target[take]
    d=pred-y
    rmse=np.linalg.norm(d)/np.sqrt(len(d))
    np.testing.assert_allclose(rmse,np.sqrt(np.mean(d**2)),atol=1.e-10,rtol=0.)
    return dict(ticks=len(y),rmse_N=rmse,mean_error_N=d.mean(),mae_N=abs(d).mean(),
               peak_error_N=abs(pred.max()-y.max()),predicted_peak_N=pred.max(),peak_N=y.max())


def evaluate(key,rows,phases,coverage,sig,duplicate):
    packet=measured(key)
    times=grid(packet)
    y,valid,index=external(key,times)
    f,vf,_=external(key,times,"flange")
    origin=onset(y,valid,index)
    fresh=np.flatnonzero((packet["joint"][:,12:]==0.).all(1))
    first=len(times)
    if origin>=0:
        hits=fresh[packet["joint_time"][fresh]>=times[origin]]
        if len(hits):
            first=int(np.searchsorted(times,packet["joint_time"][hits[0]]))
        now=np.searchsorted(packet["joint_time"],times[origin],side="right")-1
        if (packet["joint"][now,12:]==0.).all():
            first=origin
    available={}
    for m in MODES:
        p=model.predfile(key,m)
        assert sha(p)==sig["predictions"][p.name]
        a=load(p)
        step=1 if m=="fast"else 10
        mask=np.arange(len(times))//step
        np.testing.assert_array_equal(a["at"],times[::step])
        expected=view(packet,m)
        np.testing.assert_array_equal(a["valid"],expected["joint_ok"])
        np.testing.assert_array_equal(a["motion"],expected["angle_ok"])
        available[m]=a,mask,step
    simultaneous=np.logical_and.reduce([a["valid"][index0]for a,index0,_ in available.values()])
    masks=zones(valid,simultaneous,origin,first)
    common=valid&vf
    assert valid.any()
    coverage.append(dict(record=key,duplicate=duplicate,duration_s=len(y)*.002,
          observation_ticks=len(y),valid_ticks=int(valid.sum()),common_ticks=int(masks["common"].sum()),
          early_ticks=int(masks["early"].sum()),valid_early_ticks=int(masks["cover_early"].sum()),
          powered_ticks=int(masks["powered"].sum()),rising=int(origin>=0),
          external_onset_s=(times[origin]-packet["joint_time"][0])*1.e-9 if origin>=0 else "",
          first_zero_ms=(first-origin)*2 if origin>=0 and first<len(times)else "",
          raw_crossings=int(((y>FLOOR)&valid).sum()),
          peak_N=y[valid].max(),flange_change= f[common].max()if common.any()else "",
          external_common_N=y[common].max()if common.any()else ""))
    for mode,(a,ix,step)in available.items():
        for method in METHODS:
            seeds=(0,)if method in model.SIMPLE else SEEDS
            for s in seeds:
                pred=a[f"{method}_{s}"]
                out=pred[ix].astype("d")
                assert np.isfinite(out).all() and (out>=0).all()
                metrics=alarms(pred,step,valid,origin)
                line=dict(record=key,duplicate=duplicate,mode=mode,method=method,seed=s)
                rows.append(dict(**line,**metrics,**quantify(out,y,masks["whole"]),
                                common_ticks=int(masks["common"].sum()),rising=int(origin>=0)))
                for k,mask in masks.items():
                    phases.append(dict(**line,phase=k,**quantify(out,y,mask)))


def average(rows):
    numbers=[float(x)for x in rows if x!=""]
    return float(np.mean(numbers))if numbers else ""


def summary(rows,phases):
    report=[]
    aggregate=defaultdict(list)
    for r in phases:
        if not r["duplicate"]:
            aggregate[r["mode"],r["method"],r["phase"]].append(r)
    for mode in MODES:
        for label in METHODS:
            for phase in CONDITIONS:
                local=[r for r in aggregate[mode,label,phase]if r["ticks"]>0]
                trials={r["record"]for r in local}
                def mean(column):
                    return average(average(x[column]for x in local if x["record"]==k)for k in sorted(trials))
                line=dict(mode=mode,method=label,phase=phase,records=len(trials),
                      rmse_N=mean("rmse_N"),mae_N=mean("mae_N"),peak_error_N=mean("peak_error_N"),
                      bias_N=mean("mean_error_N"),mean_ticks=mean("ticks"))
                flags=[r for r in rows if not r["duplicate"]and r["mode"]==mode and r["method"]==label]
                # Report both the record count and flagged record-seed observations.
                report.append(dict(**line,scored_trials=len({r["record"]for r in flags}),
                    n_seed_records=len(flags),false_before=sum(r["false_before"]for r in flags),
                    with_event=sum(r["rising"]for r in flags),hits=sum(r["early_hit"]or 0 for r in flags),
                    delay_if_hit_ms=average(r["detection_ms"]for r in flags)))
    return report


def report():
    repeats=check()
    sig=read(SEAL)
    assert sig["input"]==sha(ROOT/"contact_checked.json")and sig["source"]==model.source()
    assert sig["weights"]=={k:sha(C/(k+"_fit.json"))for k in MODES}
    odds=cross()
    rows=[]
    phases=[]
    coverage=[]
    for key in DEV:
        evaluate(key,rows,phases,coverage,sig,repeats.get(key,""))
    sums=summary(rows,phases)
    assert len(rows)==912 and len(phases)==8208 and len(sums)==108
    outputs={}
    for name,group in zip(TABLES,[rows,phases,sums,coverage,odds],strict=True):
        f=ROOT/(name+".csv")
        export(f,group)
        outputs[f.name]=sha(f)
    write(ROOT/"contact_result.json",dict(after=sha(SEAL),source=provenance(),full_repeats=repeats,
          tables=outputs,training=len(TRAIN),held_day=len(DEV),distinct=len(DEV)-len(repeats),
          seeds=[int(s)for s in SEEDS],predictions=len(sig["predictions"]),
          evaluated=sum(r["rising"]for r in coverage)))
    print("checked",len(rows),len(phases),len(sums),flush=True)


def pilot():
    y=np.r_[np.zeros(23),np.ones(7)*35.,np.zeros(10),np.ones(152)*180.]
    n=len(y)
    idx=np.arange(n)
    ok=np.ones(n,bool)
    assert onset(y,ok,idx)==23
    assert onset(y,ok,idx*0)==-1
    no=ok.copy()
    no[24]=False
    assert onset(y,no,idx)==40
    mask=zones(ok,ok,40,90)
    assert mask["first40"].sum()==20 and mask["early"].sum()==100 and mask["powered"].sum()==50
    assert alarms(y,1,ok,40)==dict(false_before=1,early_hit=1,detection_ms=2)
    assert alarms(y[::10],10,ok,40)==dict(false_before=0,early_hit=1,detection_ms=20)
    assert alarms(y*0,1,ok,40)["detection_ms"]==""
    assert quantify(y,y,mask["whole"])["rmse_N"]==0.
    print("passed",len(mask),flush=True)


if __name__=="__main__":
    mode=sys.argv[1]
    if mode=="pilot":
        pilot()
    elif mode=="after":
        for stage in sys.argv[2:]:
            wait_stage(stage)
        pilot()
        check()
        model.lock()
        report()
    elif mode=="report":
        report()
    else:
        raise ValueError(mode)
