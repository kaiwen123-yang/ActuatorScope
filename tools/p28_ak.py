"""AK60 development records only. Requires raw inputs; never connects to an actuator."""
import argparse,json,csv,struct
from tools.bench.p22_events import records as decode_log
from pathlib import Path
import numpy as np
from tools.bench import p24_wave as w
from tools.bench import p23_audit
from p26_score import sha
from p19_bench import store_json

GROUPS=["P22","P23-band","P23-turn"]
SPLITS=["intact","drop","late"]
MODELS=["fir","qvi","clock","mixed","mixed_clock"]


def scan(folder):
    records=[];sources={}
    for k,n in zip(GROUPS,(35730,14141,22017)):
        f=folder/k/"raw.log"
        expected=(json.loads((f.parent/"audit.json").read_text())["raw_sha256"] if k=="P22" else
                  p23_audit.read_files(f.parent)[0]["log"])
        assert sha(f)==expected
        sources[k]=expected
        raw=list(decode_log(f.read_bytes().splitlines(),"can1",104))
        rx=[r for r in raw if r["direction"]=="R"]
        assert len(rx)==n and all(r["kind"] in ("status","disable_reply") for r in rx)
        valid=np.array([r["kind"]=="status" for r in rx])
        status=[r for r in rx if r["kind"]=="status"]
        adj=np.diff(np.flatnonzero(valid))==1
        t=[r["stamp_ns"] for r in status]
        payload=[bytes.fromhex(r["data"]) for r in status]
        dt=np.diff(t)[adj]*1.e-6
        assert dt.min()>0.
        u=np.array([struct.unpack(">hhhBB",x) for x in payload])
        assert u[:,-1].max()==0
        same=np.array([a==b for a,b in zip(payload,payload[1:])])
        rows=np.flatnonzero(((u[1:,1]!=0)|(u[:-1,1]!=0))&adj)
        records.append(dict(sample=k,frames=len(t),replies=n-len(t),intervals=len(dt),median_ms=np.median(dt),p95_ms=np.quantile(dt,.95),
            min_ms=dt.min(),max_ms=dt.max(),over_30ms=int((dt>30).sum()),equal_payload=int(same[adj].sum()),
            speed_nonzero_pairs=len(rows),equal_moving=int(same[rows].sum()),equal_q=int((np.diff(u[:,0])[adj]==0).sum()),
            equal_iq=int((np.diff(u[:,2])[adj]==0).sum()),q_step_deg=np.gcd.reduce(abs(np.diff(u[:,0])))*.1,
            erpm_step=int(np.gcd.reduce(abs(np.diff(u[:,1]))))*10,iq_step_A=np.gcd.reduce(abs(np.diff(u[:,2])))*.01))
    legs=w.read(folder/"P22/legs.csv")
    assert len(legs)==108 and len(w.read(folder/"P22/trials.csv"))==84
    stats=[]
    for group in ("paired","amplitude"):
        group_legs=[r for r in legs if r["group"]==group]
        for speed in sorted(set(int(r["setting_erpm"]) for r in group_legs)):
            items=[r for r in group_legs if int(r["setting_erpm"])==speed]
            stats.append(dict(group=group,setting_erpm=speed,legs=len(items),
               crossing_ms=np.median([float(r["first_crossing_ms"]) for r in items]),
               iq_peak_A=np.median([float(r["peak_abs_iq_A"]) for r in items])))
    assert sum(q["legs"] for q in stats)==108
    for k in ("trials.csv","legs.csv"):sources[k]=sha(folder/"P22"/k)
    return records,stats,sources


def acquire(folder):
    items=w.read(folder/"band/events.csv")
    meta=json.loads((folder/"band/audit.json").read_text())
    assert meta["sha256"]["log"]==w.FINGERPRINT and len(items)==27610
    parts={}
    for kind in w.WAVES:
        for rep in (1,2,3):
            block=w.build(items,kind,rep)
            events=[r for r in items if r["kind"]==kind and int(r["repetition"])==rep and
                    r["phase"] in ("target_request","response")]
            tx=np.array([int(r["mono_ns"]) for r in events[::2]],dtype=np.int64)
            rx=np.array([int(r["mono_ns"]) for r in events[1::2]],dtype=np.int64)
            slots=100+np.arange(len(block["u"]))*w.H
            block["ages"]=(tx[slots,None]-rx[slots[:,None]-np.arange(w.L,0,-1)[None]])*1.e-6
            assert block["ages"].min()>0
            parts[kind,rep]=block
    return parts


def features(h,mode,test):
    assert set(h)=={"u","hist","ages"}
    n=len(h["u"])
    mask=np.ones((n,w.L),bool)
    if test=="drop":mask[:,3::4]=False
    if test=="late":mask[:,-2:]=False
    ix=np.maximum.accumulate(np.where(mask,np.arange(w.L),0),axis=1)
    z=w.observed(h)
    z["hist"]=np.take_along_axis(z["hist"],ix[:,None],axis=2)
    a,ref=w.design(z,"fir" if mode=="fir" else "qvi")
    if mode in ("clock","mixed_clock"):
        age=np.take_along_axis(h["ages"],ix,axis=1)
        jitter=(age-20.*np.arange(w.L-1,-1,-1)[None]) / 20.
        # Relative receipt age in application clock, not motor sample time.
        ctx=np.column_stack([jitter,1.-mask])
        base=np.stack([(z["hist"][:,0]-h["u"][:,:w.L])/.1,
                        z["hist"][:,1]/10.,z["hist"][:,2]/.1],2)
        ext=np.column_stack([ctx,(base*jitter[:,:,None]).reshape(n,-1)])
        a=np.concatenate([a,np.repeat(ext[:,None],w.H,axis=1)],2)
    return a,ref


def predict(train,obs,mode,condition):
    masks=SPLITS if mode.startswith("mixed") else ["intact"]
    x=[];y=[]
    for m in masks:
        a,ref=features({k:train[k] for k in ("u","hist","ages")},mode,m)
        z=train["y"].copy();z[:,:,0]-=ref
        x.append(a.reshape(-1,a.shape[-1]));y.append(z.reshape(-1,3))
    x=np.concatenate(x);y=np.concatenate(y)
    x=np.column_stack([np.ones(len(x)),x])
    pen=np.eye(x.shape[1])*.001*len(x);pen[0,0]=0.
    coef=np.linalg.solve(x.T@x+pen,x.T@y)
    a,ref=features(obs,mode,condition)
    out=a@coef[1:]+coef[0];out[:,:,0]+=ref
    return out


def evaluate(folder,b):
    timing,legs,src=scan(folder)
    pieces=acquire(folder)
    old=w.read(folder/"wave.csv")
    assert len(old)==156
    results=[]
    for k,kind in enumerate(w.WAVES):
        fit=w.subset([pieces[w.WAVES[1-k],j] for j in (1,2)])
        test=pieces[kind,3]
        obs={key:test[key] for key in ("u","hist","ages")}
        for condition in SPLITS:
            for mode in MODELS:
                pred=predict(fit,obs,mode,condition)
                gap=pred-test["y"]
                q,v,i=np.sqrt((gap**2).mean((0,1)))
                if mode in ("qvi","fir") and condition=="intact":
                    row=next(r for r in old if r["model"]==mode and r["transfer"]=="cross" and r["test"]==kind
                             and r["run"]=="3")
                    np.testing.assert_allclose([q,v,i],[float(row[t]) for t in ("q_deg","v_erpm","iq_A")],rtol=3.e-7)
                if condition=="late":
                    poison=obs["hist"].copy();poison[:,:,-2:]=np.nan
                    np.testing.assert_array_equal(predict(fit,dict(obs,hist=poison),mode,condition),pred)
                results.append(dict(test=kind,trial=3,windows=len(pred),condition=condition,model=mode,
                    q_deg=q,v_erpm=v,iq_A=i,q95_deg=np.quantile(np.sqrt((gap[:,:,0]**2).mean(1)),.95)))
    store_json(b/"export/p28_ak.json",dict(inputs=src,code=sha(Path(__file__)),
        timing=timing,legs=legs,forecast=results,hardware="one recorded unloaded actuator; offline only"))
    print("PASS 3 raw histories, 108 legs, 30 forecast comparisons")


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("b",type=Path)
    a=p.parse_args();evaluate(a.b/"ak",a.b)
