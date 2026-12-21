"""Recorded AK60 development only. No device interfaces. All forecasts precede scoring."""
from pathlib import Path
import argparse,csv,json
import numpy as np
from tools.bench import p24_wave as w
from tools.bench.p22_events import records
from p26_score import RES,sha
from p19_bench import store_json
from p28_ak import acquire,scan

CONDITIONS=["normal","coarser","half","hidden_tail"]


def masked(item,kind):
    q=item["hist"].copy()
    if kind=="coarser":
        q[:,0]=.2*np.rint(q[:,0]/.2)
        q[:,1]=20*np.rint(q[:,1]/20.)
        q[:,2]=.02*np.rint(q[:,2]/.02)
    if kind=="half":q[:,:,1::2]=q[:,:,::2]
    if kind=="hidden_tail":q[:,:,-2:]=q[:,:,-3:-2]
    return dict(u=item["u"],hist=q)


def wave(pieces):
    # Held-out waveform, and no recorded future commands. Each source repetition
    # is an empirical predictor. These repetitions are not eight simulated worlds.
    stats=[]
    for t,signal in enumerate(w.WAVES):
        for j in (1,2,3):
            test=pieces[signal,j]
            source=[pieces[w.WAVES[1-t],k] for k in (1,2,3)]
            for cond in CONDITIONS:
                query=masked(test,cond)
                if cond=="hidden_tail":
                    fake=test["hist"].copy();fake[:,:,-2:]=np.nan
                    np.testing.assert_array_equal(masked(dict(test,hist=fake),cond)["hist"],query["hist"])
                for mode in ("fir","qvi"):
                    yh=np.stack([w.estimate(dict(masked(s,cond),y=s["y"]),query,mode)[0] for s in source])
                    forecast=yh.mean(0);err=forecast-test["y"]
                    q,v,i=np.sqrt((err**2).mean((0,1)))
                    common=dict(wave=signal,repeat=j,condition=cond,method=mode,windows=len(err),q_deg=q,erpm=v,iq_A=i)
                    for idx,label in ((0,"q"),(2,"iq")):
                        ref=query["hist"][:,0,-1,None] if idx==0 else 0.
                        def rms(x):return np.sqrt(np.mean((x-ref)**2,-1))
                        point=rms(forecast[...,idx])
                        each=rms(yh[...,idx]).mean(0)
                        real=rms(test["y"][...,idx])
                        assert (each>=point-1.e-10).all()
                        common[label+"_mean_mae"]=np.abs(point-real).mean()
                        common[label+"_cost_mae"]=np.abs(each-real).mean()
                    stats.append(common)
    return stats


def repeats(folder):
    logs=list(records((folder/"P22/raw.log").read_bytes().splitlines(),"can1",104))
    q=[t for t in logs if t["kind"]=="status"]
    ts=np.array([r["stamp_ns"] for r in q])
    raw=np.array([[r[k] for k in ("position_29","speed_erpm","iq_feedback")] for r in q])
    items=w.read(folder/"P22/legs.csv")
    assert len(items)==108
    groups=[];runs=[];values=[]
    for row in items:
        # Group by pre-existing nominal command attributes, never by a realized endpoint.
        groups.append((row["group"],float(row["nominal_span_deg"]),row["direction"],int(row["setting_erpm"])))
        runs.append(int(row["run"]))
        t=int(row["first_tx_ns"]);i=np.searchsorted(ts,t);end=np.searchsorted(ts,t+200000000,side="right")
        assert end==i+10 and ts[i-1]<t and ts[i]>=t
        y=raw[i:end].copy()
        assert abs(y[-1,0]-float(row["position_200ms_deg"]))<1.e-7
        y[:,0]-=raw[i-1,0]
        values.append(y)
    y=np.stack(values)
    runs=np.array(runs)
    rows=[]
    for group in ("paired","amplitude"):
        for r in (1,2,3):
            ix=[j for j,k in enumerate(groups) if k[0]==group and runs[j]==r]
            pred=[];mean=[];each=[];truth=[]
            for i in ix:
                train=np.array([(g==groups[i] and run!=r) for g,run in zip(groups,runs)])
                assert train.sum()==(8 if group=="paired" else 4) and not train[i]
                a=y[train];pred.append(a.mean(0))
                mean.append(np.sqrt((a.mean(0)**2).mean(0)))
                each.append(np.sqrt((a**2).mean(1)).mean(0))
                truth.append(np.sqrt((y[i]**2).mean(0)))
            e=np.sqrt(((np.stack(pred)-y[ix])**2).mean((0,1)))
            err0=np.abs(np.stack(mean)-truth).mean(0)
            err1=np.abs(np.stack(each)-truth).mean(0)
            rows.append(dict(group=group,held_run=r,legs=len(ix),q_deg=e[0],erpm=e[1],iq_A=e[2],
                    q_mean_mae=err0[0],q_cost_mae=err1[0],iq_mean_mae=err0[2],iq_cost_mae=err1[2]))
    return rows


def turns(folder):
    rec=w.read(folder/"turn/events.csv")
    result=[]
    for k in (1,2,3):
        v=[r for r in rec if r["event"]=="status" and r["phase"]=="response" and int(r["repetition"])==k]
        data=np.array([[float(r[t]) for t in ("raw_deg","speed_erpm","iq_A")] for r in v])
        ts=np.array([int(r["stamp_ns"]) for r in v])
        idx=np.arange(12,len(v)-9,10)
        assert np.all(np.diff(ts)>0)
        y=data[idx[:,None]+np.arange(10),0]
        elapsed=(ts[idx[:,None]+np.arange(10)]-ts[idx-1,None])*1.e-9
        for width in (1,4,10):
            # Estimate slope from past measured positions using observed times.
            speed=(data[idx-1,0]-data[idx-1-width,0])/((ts[idx-1]-ts[idx-1-width])*1.e-9)
            # Prefix-based nominal future spacing. Actual arrival times only score duration.
            p=data[idx-1,0,None]+speed[:,None]*(.020*np.arange(1,11))
            err=p-y
            result.append(dict(repeat=k,lag=width,windows=len(y),rms_deg=np.sqrt((err**2).mean()),
               q95_deg=np.quantile(np.sqrt((err**2).mean(1)),.95),elapsed_ms=1000.*elapsed[:,-1].mean()))
    return result


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("b",type=Path);p.add_argument("c",type=Path)
    a=p.parse_args()
    folder=a.b/"ak"
    _,_,src=scan(folder)
    prev=json.loads((RES/"p28_ak.json").read_text())
    assert src==prev["inputs"]
    rows=wave(acquire(folder))
    repeat=repeats(folder);turn=turns(folder)
    store_json(a.c/"export/p29_ak.json",dict(code=sha(Path(__file__)),source=sha(RES/"p28_ak.json"),
         inputs=src,derived={k:sha(folder/k/"events.csv") for k in ("band","turn")},
         rows=rows,legs=repeat,turns=turn,offline=True))
    print("PASS",len(rows),"waveform conditions",len(repeat),"held runs",len(turn),"turn groups")
