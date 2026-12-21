"""Out-of-cohort test of point and expected trajectory cost; no model adaptation."""
from pathlib import Path
import argparse,json,time
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import torch
from p19_bench import digest,store_json
from p26_train import configure
from p26_model import batch,tensor,slice_data,SEEDS
from p26_core import labels
from p27_eval import load as original
from p27_model import history
from p27_features import simulate
from p28_fit import load as frozen
from p28_bank import propose
from p28_eval import norm,mean
from p29_bank import location,PANELS
from p29_generate import ROOTS

NAMES=["grid","oldvote","pairvote"]
HERE=Path(__file__).resolve()
RES=HERE.parents[1]/"results"
CODE={k:digest(HERE.with_name(k)) for k in ("p29_prices.py","p29_generate.py","p28_bank.py",
      "p27_model.py","p27_features.py","p28_eval.py","p28_fit.py")}


def price(worlds,w,reference):
    y=mean(w,worlds)
    err=worlds[...,0]-reference[:,None,None]
    raw=1000.*np.sqrt(np.mean(err**2,axis=-1))
    expected=np.einsum("bw,bwk->bk",w,raw)
    mean_cost=1000.*np.sqrt(np.mean((y[...,0]-reference[:,None])**2,axis=-1))
    gap=expected-mean_cost
    assert gap.min()>-1.e-7 and np.isfinite(expected).all()
    i=mean_cost.argmin(1);j=expected.argmin(1)
    advantage=expected[np.arange(len(j)),i]-expected.min(1)
    return y,np.stack([i,j]),np.column_stack([advantage,gap.mean(1)])


def forecast(a,w,g,base,prior,paths):
    origin=mean(prior,base)
    projected=origin[:,None]+g[:,None,:,:,None]*(paths-origin[:,None])
    y,p,r=price(projected,w,a["ref"])
    expected=origin+g[...,None]*(mean(w,paths)-origin)
    np.testing.assert_allclose(y,expected,atol=3.e-12,rtol=1.e-9)
    return y,p,r


def metrics(y,t):
    err=y-t
    delta=1000.*(err[:,1:,:,0]-err[:,:1,:,0])
    q,i,s=np.sqrt((err**2).mean((1,2))).T
    return np.column_stack([np.sqrt((delta**2).mean((1,2))),1000.*q,i,s])


@torch.inference_mode()
def predict(d,b,a,nets):
    pair=propose(b,a["rx"],a["p"],a["extra"])["pair"]
    result=[]
    for k in ("oldvote","pairvote"):
        v=a if k=="oldvote" else dict(a,extra=pair[0],errors=pair[1])
        raw=simulate(d,v,1)
        base=raw["pilot"]
        obs=history(dict(v,hist=raw["hist"]))
        if k=="oldvote":
            grid=price(base[:,:4],a["w"],a["ref"])
            result.append([grid]*3)
        bank=[]
        for net in nets[k]:
            w,_,g=net(obs,tensor(raw["action"]))
            bank.append(forecast(a,norm(w),g.double().numpy(),base,norm(obs["prior"]),base))
        result.append(bank)
    return result


def pack(raw,lab):
    # Order: seed, model, samples. Labels only enter the metric calculation.
    predictions=np.stack([[metrics(record[0],lab["y"]) for record in items] for items in raw]).transpose(1,0,2,3)
    choices=np.stack([[record[1] for record in items] for items in raw]).transpose(1,0,2,3)
    audit=np.stack([[record[2] for record in items] for items in raw]).transpose(1,0,2,3)
    return predictions,choices,audit


def validate(group,a):
    if group=="feedback":
        assert (a["gain"]==.35).all() and (a["plan"][:,:,17:]==a["plan"][:,:1,17:]).all()
        assert (a["plan"][:,:,:17]==a["plan"][:,:,:1]).all()
        assert (np.ptp(a["plan"][:,:,0],axis=1)>.18).all()
    if group=="shift":assert (a["gain"]==0.).all()


def wait_data(root,c,j):
    while not (root/"bank"/f"fresh_{j:04d}.json").exists():
        if (c/"logs/generate.exit").exists():raise RuntimeError("missing input after generation")
        time.sleep(4.)


def one(job):
    x,d,b,c,panel,lo=job
    configure(5101)
    root,split=location(x,c,panel)
    nets={"oldvote":[original(x,d,s,"vote")[0] for s in SEEDS],
          "pairvote":[frozen(b,"pairvote",s)[0] for s in SEEDS]}
    chunks=[];truth=[];sources=[]
    for j in range(lo,lo+128,32):
        wait_data(root,c,j)
        a=batch(root,split,j)
        meta=root/split/f"batch_{j:04d}.json"
        assert json.loads(meta.read_text())["cfg"]["change29"]==CODE["p29_generate.py"]
        validate(panel.split("_")[0],a)
        outputs=[predict(d,b,slice_data(a,slice(t,t+16)),nets) for t in range(0,256,16)]
        y=labels(root,split,j)
        truth.append(y["score"]);sources.append(digest(meta))
        for i,v in enumerate(outputs):chunks.append(pack(v,slice_data(y,slice(i*16,i*16+16))))
        print(panel,j,flush=True)
    return [np.concatenate(z,axis=k) for z,k in zip(zip(*chunks),(2,3,2))],np.concatenate(truth),sources


if __name__=="__main__":
    p=argparse.ArgumentParser()
    for k in ("x","d","b","c"):p.add_argument(k,type=Path)
    p.add_argument("--jobs",type=int,default=6)
    a=p.parse_args()
    jobs=[(a.x,a.d,a.b,a.c,p,i) for p in PANELS for i in (0,128)]
    with ProcessPoolExecutor(a.jobs) as workers:parts=list(workers.map(one,jobs))
    z={}
    for idx,(name,ax) in enumerate((("metrics",2),("choices",3),("audit",2))):
        vals=np.stack([np.concatenate([parts[j][0][idx],parts[j+1][0][idx]],ax) for j in range(0,16,2)])
        z[name]=(vals.mean(1) if name=="metrics" else vals).astype("u1" if name=="choices" else "f")
    actual=np.stack([np.concatenate([parts[j][1],parts[j+1][1]]) for j in range(0,16,2)])
    np.testing.assert_array_equal(actual[::2],actual[1::2])
    f=a.c/"export/p29_prices.npz"
    assert not f.exists()
    np.savez_compressed(f,actual=actual[::2],**z)
    store_json(f.with_suffix(".json"),dict(sha=digest(f),panels=PANELS,roots=ROOTS,methods=NAMES,code=CODE,
        seeds=list(SEEDS),inputs=sum([r[2] for r in parts],[]),hardware=False,
        prior=[digest(RES/k) for k in ("p27_results.json","p28_world.json")]))
    print("PASS identical predicted trajectories and paired labels")
