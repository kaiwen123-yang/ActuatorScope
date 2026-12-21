"""Delayed-telemetry studies on public records and AK60. No hardware and no commands."""
import argparse,json
from types import SimpleNamespace
from pathlib import Path
import numpy as np
import p31_public as public
import p31_ak as ak
from p19_bench import store_json
from p26_score import sha,RES

MODES=["motion","fresh","lag20","lag40","refit20","refit40"]
CODE={k:sha(Path(__file__).with_name(k)) for k in ("p31_public.py","p31_ak.py","p32_real.py")}


def hold(w,lag):
    z=w.seq.copy();n=w.y.shape[2]
    if lag:z[:,-lag:,4*n:]=z[:,-lag-1:-lag,4*n:]
    return SimpleNamespace(seq=z,key=w.key,y=w.y)


def measure(a):
    idx,lookup,_=public.inputs(a.source)
    meta=json.loads((RES/"p26_public_data.json").read_text())
    assert all(sha(a.source/k)==v for k,v in meta["sources"].items())
    ref=RES/"p31_public.npz"
    old=json.loads(ref.with_suffix(".json").read_text())
    assert sha(ref)==old["sha"]
    prior=np.load(ref,allow_pickle=False)["errors"]
    report=[];values=[]
    for ds in public.p11.CORE:
        bank=[];amp={};drive={}
        for raw in public.p11.dataset(ds,a):
            v=public.panel.make(raw)
            assert all(lookup[ds,v.key][k]==v.audit[k] for k in ("sha256","input_sha256","prefix_sha256","target_sha256"))
            amp[v.key]=np.sqrt((v.y**2).mean(1))
            if ds in public.AUX:drive[v.key]=public.peak(raw,ds,v)
            bank.append(v)
        for split,train,test in public.panel.partitions(ds,bank):
            assert not {v.audit["sha256"] for v in train}&{v.audit["sha256"] for v in test}
            for task,labels in (("displacement",amp),(public.AUX.get(ds,("",))[0],drive)):
                if not labels:continue
                thr=np.quantile(np.concatenate([labels[v.key] for v in train]),.9,axis=0,method="higher")
                scale=1000. if task=="displacement" and ds!="ced" else 1.
                preds=[]
                for i,lag in enumerate((0,0,1,2,1,2)):
                    tx=train if i<4 else [hold(v,lag) for v in train]
                    vx=test if not lag else [hold(v,lag) for v in test]
                    preds.append(public.fit(tx,vx,labels,"kinematic" if not i else "all"))
                pos=0
                for v in test:
                    y=labels[v.key];hi=y>thr;rows=[]
                    for pred in preds:
                        z=pred[pos:pos+len(y)];alarm=z>thr
                        rows.append([np.abs(z-y).mean()*scale,(alarm&hi).sum(),(alarm&~hi).sum(),hi.sum(),hi.size])
                    pos+=len(y)
                    tag=[idx.index((ds,split,v.key)),task]
                    np.testing.assert_allclose(rows[:2],prior[old["index"].index(tag)][:,[0,3,4,5,6]],atol=1e-8)
                    values.append(rows);report.append(tag)
            print(ds,split,len(test),flush=True)
    f=a.v/"export/p32_public.npz";assert not f.exists() and len(report)==839
    np.savez_compressed(f,errors=np.array(values))
    store_json(f.with_suffix(".json"),dict(code=CODE,sha=sha(f),index=report,hardware=False,
       source=sha(ref),names=MODES,fields=["mae","tp","fp","events","axes_windows"]))


def delayed(piece,n):
    h=piece["hist"].copy()
    if n:h[:,:,-n:]=h[:,:,-n-1:-n]
    return dict(u=piece["u"],hist=h)


def motor(b,v):
    folder=b/"ak"
    rec=json.loads((RES/"p29_ak.json").read_text())
    assert ak.scan(folder)[2]==rec["inputs"] and all(sha(folder/k/"events.csv")==t for k,t in rec["derived"].items())
    assert ak.repeat(folder)==json.loads((RES/"p30_ak.json").read_text())["legs"]
    pieces=ak.acquire(folder);rows=[]
    for j,test in enumerate(ak.w.WAVES):
        source=ak.w.WAVES[1-j]
        data=ak.w.subset([pieces[source,i] for i in (1,2)])
        level=np.quantile(ak.peaks(data["y"]),.9,method="higher")
        for name,lag,adapt in (("fresh",0,False),("lag20",1,False),("lag40",2,False),("refit20",1,True),("refit40",2,True)):
            train=dict(delayed(data,lag if adapt else 0),y=data["y"])
            def forecast(piece):
                return ak.peaks(ak.w.estimate(train,delayed(piece,lag),"qvi")[0])
            cal=pieces[source,3]
            for held in (1,2,3):
                piece=pieces[test,held]
                pred=forecast(piece)
                if lag:
                    hidden=piece["hist"].copy();hidden[:,:,-lag:]=np.nan
                    np.testing.assert_array_equal(forecast(dict(piece,hist=hidden)),pred)
                rows+=ak.alarms(ak.peaks(piece["y"]),pred,ak.peaks(cal["y"]),forecast(cal),level,
                           dict(signal=test,condition=name,held=held))
    f=v/"export/p32_ak.json";assert not f.exists()
    store_json(f,dict(rows=rows,code=CODE,source=sha(RES/"p29_ak.json"),offline=True))
    print("PASS AK60 held records",len(rows))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    for k in ("x","b","source","v"):p.add_argument(k,type=Path)
    p.add_argument("--part",choices=("motor","public"),required=True)
    a=p.parse_args()
    a.raw=a.x/"public/P11";a.na=a.x/"public/NAD"
    if a.part=="public":measure(a)
    else:motor(a.b,a.v)
