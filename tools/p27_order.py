"""Matched simulated input permutations. Reuse the original P19 reset and sensor interface."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from unittest.mock import patch
import argparse
import numpy as np
import p27_excitation as e
import p27_recognize as rec

TEST=27122104
NAMES=["SSRR","RRSS","SRSR","RSRS"]
TAG={**e.TAG,"test":TEST,"probes":["original"]+NAMES,
     "order":e.b.digest(Path(__file__)),"recognition":e.b.digest(Path(rec.__file__))}


def packets():
    t=np.arange(60)
    # All packets have zero offset at both ends with a rest interval.
    s1=.008*np.sin(2*np.pi*t/19.)+.002*np.sin(2*np.pi*t/9.)
    s2=.009*np.sin(2*np.pi*(t/40.+.0008*t*t))
    s1*=np.sin(np.pi*t/59.)**2
    s2*=np.sin(np.pi*t/59.)**2
    # First ramp crosses the lower speed level. Second exceeds the higher one.
    r1=np.interp(t,[0,4,21,29,46,59],[0,0,.136,.136,0,0])
    r2=np.interp(t,[0,4,12,20,32,40,48,59],[0,0,-.152,-.152,.076,.076,0,0])
    for q in (s1,s2,r1,r2):q[[0,-1]]=0.
    templates=[np.concatenate([q[k] for k in range(4)]) for q in
               ((s1,s2,r1,r2),(r1,r2,s1,s2),(s1,r1,s2,r2),(r1,s1,r2,s2))]
    for x in templates:
        np.testing.assert_array_equal(np.sort(x),np.sort(templates[0]))
        np.testing.assert_array_equal(np.sort(np.diff(x,prepend=0.)),
                                      np.sort(np.diff(templates[0],prepend=0.)))
    return templates


def make(job):
    with patch.multiple(e,TEST=TEST,TAG=TAG,waveforms=packets):
        return e.make(job)


def data(root,split):
    with patch.multiple(rec,TEST=TEST,TAG=TAG):
        v=rec.records(root/"order",split)
    for k in ("amp","travel"):
        q=v[k][:,1:]
        assert q.min()>0 and np.allclose(q,q[:,0:1],atol=1.e-10,rtol=1.e-10)
    assert v["x"].shape[1:]==(5,8,240)
    return v


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("root",type=Path);cli.add_argument("--jobs",type=int,default=6)
    a=cli.parse_args()
    dest=a.root/"order"
    dest.mkdir(exist_ok=True)
    e.ref.build(dest,True)
    ins=[(dest,k,j) for k,n in (("dev",256),("train",1024)) for j in range(0,n,32)]
    with ProcessPoolExecutor(a.jobs) as pool:
        assert list(pool.map(make,ins))==[z[2] for z in ins]
    for k in ("train","dev"):
        v=data(a.root,k)
        print(k,"offset RMS and travel",v["amp"][0,1:],v["travel"][0,1:])
    print("PASS matched input histograms including increments")
