"""Within-run consistency of two quantized feedback channels. This is not a calibration."""
import argparse
import json
from pathlib import Path

import numpy as np
from tools.bench.p24_repeats import read,save

HASHES = ("44eb4c6668810f22dc025b1e53f23923bc25492758afa5bc6443867658b7357f",
          "0575961a297aff20c8cd9a58b9407e711bc00d091e87b93c4c4b723f211e7196")


def integrate(t,q,v,k,offset,shift=0):
    # Match identical endpoints for each lag control, trim three samples at both ends.
    assert -3<=shift<=3 and np.all((np.diff(t)>.015)&(np.diff(t)<.025))
    idx = np.arange(3,len(q)-3-k,k)
    if not len(idx):
        raise ValueError("short segment")
    w = v + offset*np.sign(v)
    # A shift reassigns the available speed reading, not the integration timestamps.
    v0 = np.roll(w,-shift)
    acc = np.r_[0,np.cumsum((v0[:-1]+v0[1:])*.5*np.diff(t)/14)]
    return acc[idx+k]-acc[idx]-(q[idx+k]-q[idx])


def report(paths):
    rows = []
    for p,h in zip(paths,HASHES):
        meta = json.loads((p/"audit.json").read_text())
        assert meta["sha256"]["log"]==h
        events = read(p/"events.csv")
        assert len(events)==meta["matched"]
        rows.extend([r for r in events if r["phase"]=="response"])
    for label in ("turn","chirp","multisine"):
        for k in (10,50,100):
            for offset in (0.,5.,5.460179548):
                for shift in (range(-3,4) if offset==5. and k==10 else [0]):
                    errors = []
                    for r in (1,2,3):
                        block = [e for e in rows if e["kind"]==label and int(e["repetition"])==r]
                        t = np.array([int(e["stamp_ns"]) for e in block])
                        t = (t-t[0])/1e9
                        q = np.array([float(e["unwrapped_deg"]) for e in block])
                        v = np.array([float(e["speed_erpm"]) for e in block])
                        errors.append(integrate(t,q,v,k,offset,shift))
                    for r,e in enumerate([*errors,np.concatenate(errors)],1):
                        yield dict(motion=label,intervals=k,offset_erpm=offset,shift_ticks=shift,
                                   run=r if r<4 else "all",windows=len(e),mean_deg=e.mean(),
                                   mae_deg=np.abs(e).mean(),rms_deg=np.sqrt(np.mean(e*e)),
                                   p95_deg=np.quantile(abs(e),.95),above_one_bin=int((abs(e)>.1).sum()))


def test():
    t = np.arange(201)*.02
    v = np.full(len(t),65.)
    for sign in (-1,1):
        np.testing.assert_allclose(integrate(t,sign*t*5,sign*v,10,5),0.,atol=1e-10)
        np.testing.assert_allclose(integrate(t,sign*t*5,sign*v,10,0),-sign/14,atol=1e-10)
    v = np.arange(len(t))*1.
    q = t*t*25/14
    for lag in (-3,0,3):
        np.testing.assert_allclose(integrate(t,q,v,10,0,lag),.2*lag/14,atol=1e-10)


if __name__=="__main__":
    p = argparse.ArgumentParser()
    p.add_argument("band",type=Path)
    p.add_argument("turn",type=Path)
    p.add_argument("out",type=Path)
    a = p.parse_args()
    test()
    if a.out.exists():
        raise FileExistsError(a.out)
    save(a.out,report([a.band,a.turn]))
    print("PASS signed integration and shift fixtures, 9 motion records")
