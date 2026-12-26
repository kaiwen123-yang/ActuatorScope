"""Cross-wave sensor calibration of the *frozen* simulator forecasts. No hidden-state labels."""
import sys
import numpy as np

from core38 import D, read, write, sha, signed, save, load
from after38 import wait_stage
from transfer38 import DIR, wave, inputs, targets
from predict38 import MODELS
from records38 import STORE, export_csv
from timing_records38 import ridge

SCALES = np.array([1.e3,1.,1.])
OUT = STORE/"calibration"
OUT.mkdir(exist_ok=True)


def design(v,raw,mode):
    u,r = v["cmd"],v["packet"]
    last = r[:,-12:]
    plan = v["open"][:,0]
    cmd = np.concatenate((u[:,-13:],plan),1)
    du = np.diff(cmd,axis=1)
    prior = np.stack((last[...,0]-u[:,-12:],last[...,1],last[...,2]),-1)
    # Features available at every horizon. Only the next/current and earlier requested targets appear.
    obs = np.column_stack([prior[:,-1],prior[:,-3:].mean(1),prior.mean(1)])
    fields = []
    for k in range(10):
        impulses = du[:,k+1:k+13]
        present = np.eye(10)[k]
        local = np.concatenate((impulses,(obs[:,:,None]*present).reshape(len(obs),-1)),1)
        if mode=="polynomial":
            current = impulses[:,-1]
            extra = np.column_stack([abs(current),current*abs(current),np.sign(current)])
        elif mode=="nominal":
            extra = None
        else:
            assert raw is not None
            j = max(k-2,0) if mode=="stale" else k
            extra = raw[:,j].copy().astype("d")
            extra[:,0] -= plan[:,j]
        fields.append(local if extra is None else np.column_stack([local,extra]))
    return np.stack(fields,1)


def calibrated(source,truth,source_forecast,query,query_forecast,mode):
    a,b = design(source,source_forecast,mode),design(query,query_forecast,mode)
    y = truth.copy()
    y[...,0] -= source["open"][:,0]
    out = ridge(a.reshape(-1,a.shape[2]),y.reshape(-1,3),b.reshape(-1,b.shape[2]),.01)
    out = out.reshape(len(b),10,3)
    out[...,0] += query["open"][:,0]
    return out


def pre(name,seed,kind,meta):
    f = DIR/f"lock_{kind}_{name}_{seed}.npz"
    assert meta[f.name]==sha(f)
    return load(f)["pred"]


def calibrate(pilot=False):
    for kind in (["old"] if pilot else ["old","new"]):
        m = read(DIR/(kind+".json"))
        assert sha(DIR/"inputs.json")==m["data"]
    meta = dict(read(DIR/"old.json")["files"])
    if not pilot:
        meta.update(read(DIR/"new.json")["files"])
    signature = {}
    for i,query in enumerate(wave.WAVES):
        source = wave.WAVES[1-i]
        u,v = inputs(source),inputs(query)
        out = {}
        for k,ids in MODELS.items():
            if pilot and k!="port":
                continue
            for seed in ids:
                a,b = pre(k,seed,source,meta),pre(k,seed,query,meta)
                if pilot:
                    other = dict(v,open=v["open"].copy())
                    other["open"][:,:,5:] += .001
                    second = b.copy()
                    second[:,5:]+=3.
                    for mode in ("nominal","polynomial","stale","live"):
                        np.testing.assert_array_equal(design(v,b,mode)[:,:5],design(other,second,mode)[:,:5])
                    continue
                for mode in ("live","stale"):
                    out[f"{k}_{seed}_{mode}"] = calibrated(u,targets(source),a,v,b,mode)
        if pilot:
            continue
        for mode in ("nominal","polynomial"):
            out[mode+"_0_base"] = calibrated(u,targets(source),None,v,None,mode)
        f = OUT/f"{query}.npz"
        save(f,**out)
        signature[query] = sha(f)
        print("locked calibration",query,len(out),flush=True)
    if not pilot:
        write(OUT/"calibrated.json",dict(source=signed(__file__),version=sha(DIR/"done.json"),files=signature))


def report():
    sig = read(OUT/"calibrated.json")
    totals = []
    for query in wave.WAVES:
        p = OUT/f"{query}.npz"
        assert sig["files"][query]==sha(p)
        data = load(p)
        y = targets(query)
        for label,x in data.items():
            name,seed,mode = label.split("_")
            for j,(a,b) in enumerate(zip(np.split(x,3),np.split(y,3))):
                err = (a-b)*SCALES
                rms = np.sqrt(np.mean(err**2,axis=(0,1)))
                totals.append(dict(wave=query,method=name,seed=seed,mode=mode,repeat=j+1,windows=len(a),
                    q_mrad=rms[0],v_rad_s=rms[1],current_A=rms[2],
                    current_peak_A=abs(abs(a[...,2]).max(1)-abs(b[...,2]).max(1)).mean(),
                    q_end_mrad=np.sqrt(np.mean(err[:,-1,0]**2))))
    assert len(totals)==420
    export_csv("ak_calibrated.csv",totals)


if __name__=="__main__":
    if sys.argv[1]=="check":
        calibrate(True)
    else:
        if sys.argv[1]=="after":
            wait_stage("frozen")
        calibrate()
        report()
