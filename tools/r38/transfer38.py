"""Freeze the actual single-motor model on P23 input windows; never use future received commands."""
from pathlib import Path
import sys
import numpy as np
import torch as t

from core38 import D, ROOT, SEEDS, write, read, sha, save, load, signed
from records38 import AK, STORE, single, wave, export_csv
from tools.bench.p23_signal import CENTER, position
import bank37 as bank
import fit37
import feedback37 as fb
import predict38 as predict
import model38
from base37 import SCALE, UNIT

DIR = STORE/"transfer"
DIR.mkdir(exist_ok=True)
N = 160
KEYS = ("context","coast","rx","evidence","taps","plans")


def design(ev,kind,rep):
    group = [r for r in ev if r["kind"]==kind and int(r["repetition"])==rep]
    tx = [r for r in group if r["phase"]=="target_request"]
    rx = [r for r in group if r["phase"]=="response"]
    assert [v["index"]for v in tx]==[v["index"]for v in rx]
    col = lambda a,k:np.array([float(x[k])for x in a])
    when = col(tx,"from_req_s")
    t0,t1 = col(tx,"mono_ns"),col(rx,"mono_ns")
    assert np.all(t1[:-1]<t0[1:]) and np.all(t1>t0)
    # ERPM to deg/s is division by 14 (14 pole pairs, ratio 6). Iq retains its measured sign.
    u = np.deg2rad(col(tx,"target_deg")-CENTER)
    packet = np.stack([np.deg2rad(col(rx,"raw_deg")-CENTER),np.deg2rad(col(rx,"speed_erpm")/14.),
                       col(rx,"iq_A")],1)
    index = np.arange(N,2600 if kind=="chirp" else 1600,10)
    ix = index[:,None]+np.arange(-N,0)
    plan = np.array([[u[j],*[np.deg2rad(position(kind,when[j]+.020*k)-CENTER) for k in range(1,10)]]
                    for j in index])
    assert np.max(abs(u))<=.15 and np.max(abs(plan))<=.15
    return u[ix],packet[ix],plan,packet[index[:,None]+np.arange(10)]


def prepare():
    fit37.motor.setup()
    pieces,receipt = single()
    ev = wave.read(AK/"band/events.csv")
    outputs = {}
    for kind in wave.WAVES:
        blocks = [design(ev,kind,i) for i in (1,2,3)]
        u,r,nominal,gold = [np.concatenate(v) for v in zip(*blocks)]
        ref = wave.subset([pieces[kind,i] for i in (1,2,3)])
        keep = np.tile(np.arange(len(ref["y"])//3)>=6,3)
        np.testing.assert_allclose(np.deg2rad(ref["u"][keep,12:]-CENTER),nominal,atol=1.e-13)
        np.testing.assert_allclose(np.deg2rad(ref["y"][keep,:,0]-CENTER),gold[...,0],atol=1.e-13)
        # Each cut has its own 48-packet fit followed by 112 packets of legal history.
        fit = fit37.calibration(u,r)
        b = bank.observe(fit,u,r)
        b["plans"] = bank.branch(b,nominal[:,None])
        v = DIR/(kind+".npz")
        save(v,cmd=u,packet=r,open=nominal[:,None],**b,**{"fit_"+k:x for k,x in fit.items()})
        target = DIR/(kind+"_target.npz")
        save(target,truth=gold)
        outputs[kind] = dict(source=sha(v),truth=sha(target),windows=len(gold),median_fit=float(np.median(fit["score"])))
        print(kind,outputs[kind],flush=True)
    write(DIR/"inputs.json",dict(outputs=outputs,raw=receipt["source"],length=N,
          code=signed(__file__,wave.__file__,bank.__file__,fit37.__file__)))


def inputs(kind):
    f = DIR/(kind+".npz")
    assert sha(f)==read(DIR/"inputs.json")["outputs"][kind]["source"]
    return load(f)


def targets(kind):
    f = DIR/(kind+"_target.npz")
    assert sha(f)==read(DIR/"inputs.json")["outputs"][kind]["truth"]
    return load(f)["truth"]


def forecast(name,net,b):
    if name=="full":
        obj = predict.old.observer(name,net,b,slice(None))
        return obj.plan_inputs(b["open"])[:,0,:,:3]
    x = fb.tensor_bank({k:b[k]for k in KEYS})
    state = fb.history(net,x)
    return fb.open_wave(name,net,state,x["plans"])[:,0,:,:3]


@t.inference_mode()
def predict_all(which):
    predict.setup()
    info = {}
    for name,ids in predict.MODELS.items():
        if (name in model38.METHODS)!=(which=="new"):
            continue
        for seed in ids:
            net = predict.network(name,seed)
            key = f"{name}_{seed}"
            for k in wave.WAVES:
                v = inputs(k)
                batches = []
                for j in range(0,len(v["cmd"]),128):
                    x = {f:a[j:j+128]for f,a in v.items()}
                    y = forecast(name,net,x)
                    batches.append(y.cpu().numpy())
                f = DIR/f"lock_{k}_{key}.npz"
                save(f,pred=np.concatenate(batches))
                info[f.name] = sha(f)
            print("locked",key,flush=True)
    write(DIR/(which+".json"),dict(data=sha(DIR/"inputs.json"),files=info,source=signed(__file__)))


def measure(rows,kind,method,seed,mode,estimate,y):
    for j,(a,b) in enumerate(zip(np.split(estimate,3),np.split(y,3)),1):
        err = a-b
        rms = np.sqrt(np.mean(err**2,axis=(0,1)))
        end = np.sqrt(np.mean(err[:,-1]**2,axis=0))
        peak = np.mean(abs(abs(a[...,2]).max(1)-abs(b[...,2]).max(1)))
        rows.append(dict(wave=kind,repeat=j,method=method,seed=seed,mode=mode,n=len(a),
                  drive_mrad=1000*rms[0],speed_rad_s=rms[1],current_A=rms[2],last_mrad=1000*end[0],
                  peak_error_A=peak))


def report():
    heads = {k:read(DIR/(k+".json"))for k in ("old","new")}
    for k,v in heads.items():
        assert v["data"]==sha(DIR/"inputs.json")
        for f,h in v["files"].items():
            assert sha(DIR/f)==h
    rows = []
    pieces = single()[0]
    for i,k in enumerate(wave.WAVES):
        truth = targets(k)
        v = inputs(k)
        for name,ids in predict.MODELS.items():
            for seed in ids:
                f = DIR/f"lock_{k}_{name}_{seed}.npz"
                assert f.name in heads["new" if name in model38.METHODS else "old"]["files"]
                y = load(f)["pred"]
                measure(rows,k,name,seed,"frozen",y,truth)
                measure(rows,k,name,seed,"sensor_grid",np.rint(y/UNIT)*UNIT,truth)
        last = np.repeat(v["packet"][:,-1:],10,axis=1)
        measure(rows,k,"last",0,"simple",last,truth)
        literal = np.zeros_like(last)
        literal[...,0] = v["open"][:,0]
        measure(rows,k,"command",0,"simple",literal,truth)
        for mode in ("qvi","fir","delay"):
            ans = []
            for j in (1,2,3):
                rows_in = pieces[k,j]
                z = np.mean([wave.estimate(pieces[wave.WAVES[1-i],n],wave.observed(rows_in),mode)[0]
                            for n in (1,2,3)],0)[6:]
                ans.append(np.stack([np.deg2rad(z[...,0]-CENTER),np.deg2rad(z[...,1]/14.),z[...,2]],-1))
            measure(rows,k,mode,0,"other_wave_fit",np.concatenate(ans),truth)
    export_csv("frozen_ak.csv",rows)
    print("reported",len(rows))


if __name__=="__main__":
    action = sys.argv[1]
    if action=="prepare":
        prepare()
    elif action=="report":
        report()
    else:
        assert action in ("old","new")
        predict_all(action)
