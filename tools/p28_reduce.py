"""Post-hoc factorial decision diagnostic. Keep the same physical hypotheses and posterior."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import argparse,json
import numpy as np
import torch
from p26_train import configure
from p26_model import batch,slice_data
import p26_core as core
from p28_bank import propose,VIEWS
from p28_eval import history,simulate,tensor,load,norm,mean,SEEDS,RES
from p28_confirm_generate import SEEDS as ROOTS
from p19_bench import digest,store_json

RULES=["gated_mean","gated_cost","raw_mean","raw_cost","gated_cost41","raw_cost41"]
CODE={k:digest(Path(__file__).with_name(k)) for k in
      ("p28_reduce.py","p28_eval.py","p28_confirm.py","p28_bank.py")}


@torch.inference_mode()
def one(d,a,models):
    z=simulate(d,a,1)
    h=history(dict(a,hist=z["hist"]))
    paths=z["pilot"]
    prior=mean(norm(h["prior"]),paths)[...,0]
    out=[];peak=0.
    for net in models:
        w,_,g=net(h,tensor(z["action"]))
        w=norm(w)
        g=g.double().numpy()
        choices=[]
        for coeff in (g,np.ones_like(g)):
            # Z_i follows the candidate gate while preserving the same w-weighted mean.
            zq=prior[:,None]+coeff[:,None]*(paths[...,0]-prior[:,None])
            avg=np.einsum("bw,bwkt->bkt",w,zq)
            expected=prior+coeff*(mean(w,paths)[...,0]-prior)
            np.testing.assert_allclose(avg,expected,atol=2.e-12,rtol=1.e-10)
            peak=max(peak,np.abs(avg-expected).max())
            ref=a["ref"][:,None]
            m=1000.*np.sqrt(((avg-ref)**2).mean(-1))
            r=1000.*np.sqrt(((zq-ref[:,None])**2).mean(-1))
            c=np.einsum("bw,bwk->bk",w,r)
            assert (c>=m-1.e-8).all()
            choices.extend([m,c])
        out.append(np.stack(choices))
    return np.stack(out),peak


def worker(args):
    d,b,k,v,lo=args
    configure(5101)
    core.ROOTS["fresh"]=ROOTS[k]
    root=b/"confirm"/k/v
    nets=[load(b,"pairvote",seed)[0] for seed in SEEDS]
    records=[];largest=0.
    for j in range(lo,lo+128,32):
        a=batch(root,"fresh",j)
        pair=propose(b,a["rx"],a["p"],a["extra"])["pair"]
        a.update(extra=pair[0],errors=pair[1])
        for t in range(0,256,16):
            scores,peak=one(d,slice_data(a,slice(t,t+16)),nets)
            records.append(scores);largest=max(largest,peak)
        print(k,v,j,flush=True)
    return np.concatenate(records,axis=2),largest


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("d",type=Path);p.add_argument("b",type=Path);p.add_argument("--jobs",type=int,default=4)
    a=p.parse_args()
    tasks=[(a.d,a.b,k,v,t) for k in ROOTS for v in VIEWS for t in (0,128)]
    with ProcessPoolExecutor(a.jobs) as pool:result=list(pool.map(worker,tasks))
    x=np.stack([np.concatenate([result[i][0],result[i+1][0]],axis=2) for i in range(0,8,2)])
    selected=x.argmin(-1)
    prior=np.load(a.b/"export/p28_confirm.npz",allow_pickle=False)["picks"]
    for j,k in ((0,0),(3,2)):np.testing.assert_array_equal(selected[:,:,j],prior[:,:,k])
    gap=[]
    for j in (0,2):
        cost=x[:,:,j+1]
        lead=np.take_along_axis(cost,selected[:,:,j,...,None],axis=-1)[...,0]-cost.min(-1)
        assert lead.min()>=0.
        gap.append(lead)
    path=a.b/"export/p28_reduce.npz"
    assert not path.exists()
    np.savez_compressed(path,picks=selected.astype("u1"),benefit=np.stack(gap,2),
          jensen=(x[:,:,[1,3]]-x[:,:,[0,2]]).mean(-1).astype("f"))
    store_json(path.with_suffix(".json"),dict(code=CODE,sha=digest(path),rules=RULES,
          parent=digest(a.b/"export/p28_confirm.json"),peak=max(z[1] for z in result),hardware=False))
    print("PASS equal mean predictions, Jensen inequality and both original decisions")
