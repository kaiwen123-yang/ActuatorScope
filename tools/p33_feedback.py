"""Within-trajectory update after the third sample. Compare fresh and late innovations."""
from pathlib import Path
import argparse,json
import numpy as np
from p32_tables import sha,RES
from p19_bench import store_json
from p31_public import panel,inputs,p11
from p31_ak import w,acquire,scan,repeat,peaks

CODE={k:sha(Path(__file__).with_name(k)) for k in ("p31_public.py","p31_ak.py","p28_ak.py","p33_feedback.py")}
METHODS=["open","hold","fit","stale","age_fit"]
SAMPLES=[0,2]


def slopes(y,seen,p):
    # Project the future residual on an earlier observation error, per axis and future time.
    # Coefficients are fitted exclusively inside the original training fold.
    delta=y[:,3:]-p[:,3:]
    result=[]
    for k in SAMPLES:
        e=seen[:,k]-p[:,k]
        den=(e**2).sum(0)
        result.append(np.clip((e[:,None]*delta).sum(0)/(1.01*den+1e-12),-2.,2.))
    return result


def correct(p,obs,gains):
    # Only the first and third measurements can be passed to this function.
    assert obs.shape==(len(p),2,p.shape[-1])
    earlier,latest=(obs[:,i,None]-p[:,k:k+1] for i,k in enumerate(SAMPLES))
    z=p[:,3:]
    return np.stack((z,z+latest,z+latest*gains[1],z+earlier*gains[1],z+earlier*gains[0]))


def public(a):
    idx,lookup,_=inputs(a.source)
    data=json.loads((RES/"p26_public_data.json").read_text())
    assert all(sha(a.source/k)==v for k,v in data["sources"].items())
    scores=np.full((430,5,7),np.nan)
    for name in p11.CORE:
        bank=[]
        for raw in p11.dataset(name,a):
            r=panel.make(raw)
            assert all(lookup[name,r.key][k]==r.audit[k] for k in ("sha256","input_sha256","prefix_sha256","target_sha256"))
            bank.append(r)
        for split,tr,te in panel.partitions(name,bank):
            assert not {r.audit["sha256"] for r in tr}&{r.audit["sha256"] for r in te}
            pred=panel.regress(tr,tr,"full")
            g=slopes(panel.cat(tr,"y"),panel.cat(tr,"realized"),pred)
            estimate=panel.regress(tr,te,"full")
            offset=0
            for r in te:
                p=estimate[offset:offset+len(r.y)];offset+=len(r.y)
                out=correct(p,r.realized[:,SAMPLES],g)
                altered=r.realized[:,SAMPLES].copy();altered[:,1]=np.nan
                np.testing.assert_array_equal(out[3:],correct(p,altered,g)[3:])
                scale=1. if name=="ced" else 1000.
                i=idx.index((name,split,r.key))
                assert np.isnan(scores[i]).all()
                scores[i]=np.sqrt(((out-r.y[None,:,3:])**2).mean((1,3)))*scale
            print(name,split,offset,flush=True)
    assert np.isfinite(scores).all()
    return dict(rms=scores)


def forecast(tr,d):
    return w.estimate(tr,w.observed(d),"qvi")[0]


def motor(a):
    folder=a.b/"ak";m=json.loads((RES/"p29_ak.json").read_text())
    assert scan(folder)[2]==m["inputs"] and all(sha(folder/k/"events.csv")==sig for k,sig in m["derived"].items())
    assert repeat(folder)==json.loads((RES/"p30_ak.json").read_text())["legs"]
    pieces=acquire(folder)
    rms=[];peak=[];age=[]
    for j,target in enumerate(w.WAVES):
        source=w.WAVES[1-j]
        tr=w.subset([pieces[source,r] for r in (1,2)])
        base=forecast(tr,tr);g=slopes(tr["y"],tr["y"],base)
        threshold=np.quantile(peaks(tr["y"][:,3:]),.9,method="higher")
        def output(d):
            p=forecast(tr,d)
            return correct(p,d["y"][:,SAMPLES],g)
        cal=pieces[source,3]
        neg=peaks(cal["y"][:,3:])<=threshold
        cut=np.quantile(np.abs(output(cal)[...,2])[:,neg].max(2),.95,axis=1,method="higher")
        for held in (1,2,3):
            d=pieces[target,held]
            z=output(d);fake=d["y"].copy();fake[:,3:]=np.nan
            np.testing.assert_array_equal(output(dict(d,y=fake)),z)
            rms.append(np.sqrt(((z-d["y"][None,:,3:])**2).mean(1)))
            y=peaks(d["y"][:,3:]);p=np.abs(z[...,2]).max(2)
            hit=p>cut[:,None];high=y>threshold
            peak.append(np.stack([np.abs(p-y).mean(1),np.full(5,len(y)),np.full(5,high.sum()),
                hit[:,high].sum(1),hit[:,~high].sum(1),cut],1))
            # Time of request 4 minus delivery of responses 1 and 3.
            events=[r for r in w.read(folder/"band/events.csv") if r["kind"]==target and
                    int(r["repetition"])==held and r["phase"] in ("target_request","response")]
            tx=np.asarray([int(r["mono_ns"]) for r in events[::2]])
            rx=np.asarray([int(r["mono_ns"]) for r in events[1::2]])
            pos=100+np.arange(len(y))*10
            times=(tx[pos+3,None]-rx[pos[:,None]+SAMPLES])*1.e-6
            assert times.min()>0
            age.append(np.quantile(times,[.5,.95],axis=0))
    return dict(rms=np.stack(rms),peak=np.stack(peak),age=np.stack(age))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    for k in ("x","b","source","z"):p.add_argument(k,type=Path)
    p.add_argument("--part",choices=("motor","public"),required=True)
    a=p.parse_args();a.raw=a.x/"public/P11";a.na=a.x/"public/NAD"
    data=public(a) if a.part=="public" else motor(a)
    for x in data.values():assert np.isfinite(x).all()
    dest=a.z/"export"/f"p33_{a.part}.npz";assert not dest.exists()
    np.savez_compressed(dest,**data)
    store_json(dest.with_suffix(".json"),dict(code=CODE,sha=sha(dest),hardware=False,part=a.part,methods=METHODS,
          source=sha(RES/("p26_public_data.json" if a.part=="public" else "p29_ak.json"))))
    print("PASS",a.part,{k:v.shape for k,v in data.items()})
