"""Frozen P27 recognizers on held-out arrangements. Synthetic inputs only."""
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from unittest.mock import patch
import argparse,json
import numpy as np
import torch
import p27_order_fit as fit
import p27_excitation as e
from p27_natural import bank,classes
from p19_bench import digest,store_json

NAMES=["SSRR","RSRS","swap","reverse","release","packed"]
CODE={k:digest(Path(__file__).with_name(k)) for k in ("p28_excitation.py","p27_excitation.py",
          "p27_order_fit.py","p27_order.py","p27_natural.py","p27_recognize.py")}
TAG={**e.TAG,"test":28122102,"probes":["original"]+NAMES,"code":CODE}
RES=Path(__file__).resolve().parents[1]/"results"


def signals():
    from p27_order import packets
    old=packets()
    s,t,r,q=np.split(old[0],4)
    # Move the amplitude order, exchange direction in time, or redistribute zero holds.
    z=[old[0],old[3],np.concatenate([t,q,s,r]),old[0][::-1],
       np.concatenate([r[:47],t,q[:49],np.zeros(24),s]),
       np.concatenate([s,r[:47],q[:49],t,np.zeros(24)])]
    assert len(set(x.tobytes() for x in z))==6
    for x in z:
        np.testing.assert_array_equal(np.sort(x),np.sort(old[0]))
        np.testing.assert_allclose(np.sort(abs(np.diff(x,prepend=0.))),
                                   np.sort(abs(np.diff(old[0],prepend=0.))),atol=1.e-12)
        assert x[0]==0 and x[-1]==0
    return z


def make(task):
    with patch.multiple(e,TEST=TAG["test"],TAG=TAG,waveforms=signals):return e.make(task)


@torch.inference_mode()
def evaluate(d,b):
    with patch.multiple(fit.rec,TEST=TAG["test"],TAG=TAG):
        v=fit.rec.records(b/"waveforms","dev")
    with patch.object(fit,"packets",signals):x=fit.inputs(v)
    lookup=bank(np.stack(signals()))
    theta=torch.from_numpy(v["theta"])
    y=classes(theta)
    old=json.loads((RES/"p27_order.json").read_text())
    out=[]
    for mode in ("plain","responses","events","shift"):
        for s in fit.rec.SEEDS:
            k="events" if mode=="shift" else mode
            f=d/"private/order"/f"{k}_{s}.pt"
            assert digest(f)==next(t["sha"] for t in old["models"] if t["seed"]==s and t["mode"]==k)
            model=fit.make(k)
            model.load_state_dict(torch.load(f,weights_only=True,map_location="cpu"));model.eval()
            per=[]
            for i in range(len(NAMES)):
                z=torch.cat([model(q,lookup[i:i+1].expand(len(q),-1,-1,-1),mode=="shift")
                             for q in x[:,i].split(64)])
                t=fit.rec.error((z.logsumexp(2).reshape(-1,4,3),z.logsumexp(1).reshape(-1,3,3)),theta)
                per.append(np.column_stack([t[:,[0,4,9,10]],(z.flatten(1).argmax(1)!=y).numpy()]))
            out.append(np.stack(per))
    f=b/"export/p28_excitation.npz"
    assert not f.exists()
    np.savez_compressed(f,metrics=np.stack(out).reshape(4,3,6,1024,5).astype("f"),
        duty=v["flags"][:,1:].astype("f"),rms=v["amp"][:,1:],travel=v["travel"][:,1:])
    store_json(f.with_suffix(".json"),dict(sha=digest(f),tag=TAG,old=digest(RES/"p27_order.json"),
          models=["plain","responses","events","shift"],names=NAMES,hardware=False))
    print("PASS six orders, 256 parents, three frozen seeds")


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("d",type=Path);p.add_argument("b",type=Path);p.add_argument("--jobs",type=int,default=4)
    a=p.parse_args()
    folder=a.b/"waveforms";folder.mkdir(exist_ok=True)
    fit.rec.configure(5101)
    signals()
    e.ref.build(folder,True)
    jobs=[(folder,"dev",i) for i in range(0,256,32)]
    with ProcessPoolExecutor(a.jobs) as pool:
        assert list(pool.map(make,jobs))==[t[2] for t in jobs]
    evaluate(a.d,a.b)
