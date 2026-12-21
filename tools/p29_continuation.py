"""Paired continuation diagnostic. Preserve the exact first 17 ticks and change only the suffix law."""
import argparse,json
from pathlib import Path
from unittest.mock import patch
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import torch
import p19_bench as sim
import p19_reference as ref
import p21_cache as pc
from p26_model import SEEDS,batch,tensor
from p26_train import configure
from p25_prepare import integrate
from p29_generate import ROOTS,scenario
from p28_bank import propose
from p28_fit import load
from p27_model import history
from p27_features import simulate
from p28_eval import norm
from p29_bank import location
from p19_bench import digest,store_json

CODE={k:digest(Path(__file__).with_name(k)) for k in ("p29_generate.py","p29_continuation.py",
           "p28_bank.py","p27_features.py","p25_prepare.py")}
RES=Path(__file__).resolve().parents[1]/"results"


def simulated(root,j):
    def build(split,i):
        assert split=="dev"
        return scenario("feedback",i)
    with patch.dict(sim.SEEDS,dev=(ROOTS["feedback"],256)),patch.object(sim,"design",build):
        z=sim.batch("dev",j)
    engine=ref.build(root/"fresh",True)
    p,m,e=z["params"],z["mech"],z["external"]
    u=z["u"];n=len(u)
    h,cut,aux=sim.rollout(engine,sim.initial(u),p,m,e[:,:240],u[:,None],np.zeros((n,1)),64)
    prefix,after,actions=sim.rollout(engine,cut[:,0],p,m,e[:,240:257],z["plan"][:,:,:17],z["gain"],64)
    assert (actions[...,1]==actions[:,:,:1,1]).all()
    result=[]
    for feedback in (False,True):
        y,end,actual=sim.rollout(engine,after.reshape(-1,19),p.repeat(7,0),m.repeat(7,0),e[:,257:].repeat(7,0),
                                  z["plan"][:,:,17:].reshape(-1,1,183),
                                  (z["gain"] if feedback else np.zeros_like(z["gain"])).reshape(-1,1),64)
        q=np.concatenate([prefix[...,4],y[:,:, :,4].reshape(n,7,183)],2)
        result.append(1000*np.sqrt(((q-z["ref"][:,None])**2).mean(2)))
    return np.stack(result)


def simulate_open(root,a,raw,params):
    # C++ buffers are float64. Reconstruct the cut from command history, not rounded saved pilot state.
    lib=pc.native(root)
    u=a["rx"][:,:,0].repeat(8,0)
    n=len(a["rx"])
    flat=params.reshape(n*8,16)
    _,s,_=integrate(lib,sim.initial(u),flat,u[:,None],np.zeros((len(u),1)))
    _,after,first=integrate(lib,s[:,0],flat,a["plan"][:,:,:17].repeat(8,0),a["gain"].repeat(8,0))
    _,_,tail=integrate(lib,after.reshape(-1,19),flat.repeat(7,0),
                        a["plan"][:,:,17:].repeat(8,0).reshape(-1,1,183),np.zeros((n*8*7,1)))
    q=np.concatenate([first,tail.reshape(n*8,7,183)],2).reshape(n,8,7,200).astype("f")
    np.testing.assert_array_equal(q[...,:17],raw[...,:17])
    return q


@torch.inference_mode()
def forecasts(root,d,b,a,nets):
    par=propose(b,a["rx"],a["p"],a["extra"])["pair"]
    item=dict(a,extra=par[0],errors=par[1])
    raw=simulate(d,item,1)
    h=history(dict(item,hist=raw["hist"]))
    y=raw["pilot"][...,0]
    q=simulate_open(root,item,y,np.concatenate([a["p"],par[0]],1))
    allpaths=np.stack([q,y]).astype(float)
    costs=1000.*np.sqrt(((allpaths-a["ref"][None,:,None,None])**2).mean(-1))
    choices=[]
    for net in nets:
        # No proposal change and no candidate gate in either comparison.
        w=norm(net.infer_history(h)[0])
        avg=np.einsum("bw,nbwkt->nbkt",w,allpaths)
        point=((avg-a["ref"][None,:,None])**2).mean(-1)
        expected=np.einsum("bw,nbwk->nbk",w,costs)
        choices.append(np.stack([point.argmin(-1),expected.argmin(-1)],1))
    return np.stack(choices)


def one(job):
    x,d,b,c,j=job
    configure(5101)
    nets=[load(b,"pairvote",s)[0] for s in SEEDS]
    out=[]
    for view in ("dense","coarse"):
        root,phase=location(x,c,"feedback_"+view)
        a=batch(root,phase,j)
        pred=[forecasts(root,d,b,{k:v[t:t+16] for k,v in a.items()},nets) for t in range(0,256,16)]
        out.append(np.concatenate(pred,-1))
    truth=simulated(c/"new/feedback/dense",j)
    with np.load(RES/"p29_prices.npz",allow_pickle=False) as data:
        np.testing.assert_allclose(truth[1],data["actual"][3,j*8:(j+32)*8],atol=1.e-9,rtol=1.e-9)
    print("PASS split continuation truth and prefixes",j,flush=True)
    return np.stack(out),truth


if __name__=="__main__":
    p=argparse.ArgumentParser()
    for k in ("x","d","b","c"):p.add_argument(k,type=Path)
    p.add_argument("--jobs",type=int,default=5)
    a=p.parse_args()
    jobs=[(a.x,a.d,a.b,a.c,j) for j in range(0,256,32)]
    with ProcessPoolExecutor(a.jobs) as workers:res=list(workers.map(one,jobs))
    path=a.c/"export/p29_continuation.npz"
    assert not path.exists()
    np.savez_compressed(path,actual=np.concatenate([z[1] for z in res],1),
                          picks=np.concatenate([z[0] for z in res],-1).astype("u1"))
    store_json(path.with_suffix(".json"),dict(code=CODE,sha=digest(path),source=digest(RES/"p29_prices.json"),
         seed=ROOTS["feedback"],seeds=list(SEEDS),views=["dense","coarse"],hardware=False))
    print("PASS open and shared feedback suffix")
