"""Separate synthetic 240 ms identification probes. No device access or future commands."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from unittest.mock import patch
import argparse,json
import numpy as np
import p19_bench as b
import p19_reference as ref

TEST=27122102
WAVE=("original","small","ramp","mixed")
TAG=dict(train=19122001,test=TEST,recipe=b.digest(Path(__file__)),source=ref.code(),step=64,probes=list(WAVE))


def waveforms():
    # The time, not the energy, is matched. Position offsets here are simulated only.
    t=np.arange(240)
    smooth=np.sin(2*np.pi*t/45.)*.006+np.sin(2*np.pi*t/24.)*.0025
    ramp=np.zeros(240)
    for begin,end,sl in [(15,40,.007),(58,76,-.019),(92,106,.023),
                         (128,169,-.008),(182,199,.020),(208,224,-.011)]:
        ramp[begin:end]=sl
    ramp=np.cumsum(ramp)
    mixed=smooth.copy()
    mixed[112:]=ramp[:128]
    return smooth,ramp,mixed


def make(task):
    dest,split,start=task
    path=dest/f"{split}_{start:04}.npz"
    cfg=dict(tag=TAG,split=split,start=start)
    if path.with_suffix(".json").exists():
        assert json.loads(path.with_suffix(".json").read_text())==dict(cfg=cfg,sha=b.digest(path))
        return start
    seed=19122001 if split=="train" else TEST
    with patch.dict(b.SEEDS,dev=(seed,1024 if split=="train" else 256)):
        d=b.batch(split,start)
    u=d["u"].copy()
    sign=np.sign(u[:,154]-u[:,0])[:,None]
    values=[];flags=[];amplitudes=[];activity=[]
    idx=np.arange(len(u))%8<4
    for signal in (u,*(u[:,:1]+sign*r for r in waveforms())):
        # Both paired copies use the same clock and noise as in the original generator.
        h,_,aux=b.rollout(ref.build(dest,True),b.initial(signal),d["params"],d["mech"],
                      d["external"][:,:240],signal[:,None],np.zeros((len(u),1)),64)
        obs=b.sensors(dict(u=signal,key=d["key"]),dict(h=h[:,0]))
        valid=obs["fresh"][:,0].astype(bool)
        xy=obs["counts"][:,0]*np.array([b.RES[0],.01])
        first=np.column_stack([signal[:,0],np.zeros(len(u))])
        j=np.maximum.accumulate(np.where(valid,np.arange(1,241),0),axis=1)
        q,i=np.concatenate([first[:,None],xy],1)[np.arange(len(u))[:,None],j].transpose(2,0,1)
        def diff(x):return np.diff(x,axis=1,prepend=x[:,:1])
        age=(obs["age"][:,1].astype(float)-2.)*valid
        x=np.stack([signal/.3,(signal-q)/.1,diff(signal)/.01,diff(q)/.003,
                    i/4.,diff(i)/.3,valid,age],axis=1)
        values.append(x[idx].clip(-12,12).astype("f"))
        flags.append(aux[idx,0,:,3:5].mean(1))
        amplitudes.append(np.sqrt(np.mean((signal[idx]-signal[idx,:1])**2,axis=1)))
        activity.append(np.abs(diff(signal[idx])).sum(1))
    np.savez_compressed(path,x=np.stack(values,1),flags=np.stack(flags,1),
             amp=np.stack(amplitudes,1),travel=np.stack(activity,1),
             theta=d["params"][idx][:,[7,10,11,12]],key=d["key"][idx])
    b.store_json(path.with_suffix(".json"),dict(cfg=cfg,sha=b.digest(path)))
    print(split,start,flush=True)
    return start


if __name__=="__main__":
    cli=argparse.ArgumentParser();cli.add_argument("folder",type=Path)
    cli.add_argument("--jobs",type=int,default=4)
    a=cli.parse_args()
    a.folder.mkdir(parents=True,exist_ok=True)
    ref.build(a.folder,True)
    work=[(a.folder,k,i) for k,n in [("train",1024),("dev",256)] for i in range(0,n,32)]
    with ProcessPoolExecutor(a.jobs) as pool:
        assert list(pool.map(make,work))==[x[2] for x in work]
    print("PASS 4 time-matched excitation designs")
