"""Post-hoc diagnostics only. Oracle routines deliberately require true outcomes."""
from itertools import combinations
from pathlib import Path
import argparse
import numpy as np
import torch
from p19_bench import digest,store_json,require
from p21_train import SEEDS
from p21_data import read,FEATURES
from fork.p21_model import Actuator


def effects(y):
    return y[...,1:,:]-y[...,:1,:]


def rmse(pred,truth):
    return np.sqrt(np.mean((pred-truth)**2,axis=(-1,-2)))


def oracle(world,target):
    """Distance to the convex hull of FOUR 6x200 vectors, one weight per world."""
    n=len(world)
    v=world.reshape(n,4,-1)
    q=target.reshape(n,-1)
    best=np.full(n,np.inf)
    w=np.zeros((n,4))
    # Check every nonempty face, including vertices; an infeasible unconstrained
    # minimum on a face has a constrained minimum on its boundary.
    for count in range(1,5):
        for ids in combinations(range(4),count):
            edge=v[:,ids[-1]]
            if count==1:
                weights=np.ones((n,1))
            else:
                a=v[:,ids[:-1]]-edge[:,None]
                G=a@a.transpose(0,2,1)
                z=np.linalg.pinv(G,rcond=1e-12,hermitian=True)@(a@(q-edge)[:,:,None])
                weights=np.column_stack([z[:,:,0],1.-z.sum((1,2))])
            active=(weights>=-1.e-8).all(1)
            weights=weights.clip(0)
            weights/=weights.sum(1,keepdims=True)
            pred=(v[:,ids]*weights[:,:,None]).sum(1)
            sq=((pred-q)**2).mean(1)
            take=active&(sq<best)
            best[take]=sq[take]
            w[take]=0.
            w[np.ix_(take,ids)]=weights[take]
    vhat=(w[:,:,None]*v).sum(1)
    # First-order optimality on every vertex of the simplex.
    kkt=((vhat-q)[:,None]*(v-vhat[:,None])).mean(-1)
    require(kkt.min()>-1e-6,"invalid convex lower envelope")
    return np.sqrt(best),w


def unit():
    rng=np.random.default_rng(21)
    z=rng.normal(size=(20,4,6,200))
    z[0,2]=z[0,1]
    w=rng.dirichlet(np.ones(4),20)
    e,a=oracle(z,(w[:,:,None,None]*z).sum(1))
    assert e.max()<1e-10 and a.min()>=0
    e,a=oracle(np.zeros_like(z),np.ones_like(z[:,0]))
    np.testing.assert_allclose(e,1.)
    print("PASS convex interior, repeated worlds and zero support")


@torch.inference_mode()
def main(root,folder):
    unit()
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.cuda.set_per_process_memory_fraction(.06)
    raw=read(root,"dev",[*FEATURES,"y"])
    nets=[]
    for seed in SEEDS:
        model=Actuator("guided","base")
        file=root/"run"/f"base_guided_{seed}"/"final.pt"
        model.load_state_dict(torch.load(file,map_location="cpu",weights_only=True))
        nets.append(model.eval().cuda())
    result=[]
    for start in range(0,8192,128):
        sl=slice(start,start+128)
        x={k:torch.tensor(np.asarray(raw[k][sl]),device="cuda") for k in FEATURES}
        # Compute predictions and separate the weight and additive paths without labels.
        prior=(x["world"]*x["weights"][:,:,None,None,None]).sum(1)
        alternatives=[prior]
        for model in nets:
            y=model(x)
            weight=(x["world"]*y["weights"][:,:,None,None,None]).sum(1)
            residual=y["y"]-weight
            alternatives.extend((weight,prior+residual,y["y"]))
        pred=effects(torch.stack(alternatives,1)[...,0].double().cpu().numpy())*1000
        truth=effects(raw["y"][sl,...,0].astype(float))*1000
        worlds=effects(raw["world"][sl,...,0].astype(float))*1000
        observed=rmse(pred,truth[:,None])
        vertices=rmse(worlds,truth[:,None])
        best,w=oracle(worlds,truth)
        require(np.all(best<=vertices.min(1)+1e-6) and np.all(best<=observed[:,0]+.001),"envelope")
        result.append(np.column_stack([observed,vertices.min(1),best,w]))
    rows=np.vstack(result)
    with np.load(folder/"p21_stats.npz",allow_pickle=False) as z:
        ids=[z["names"].tolist().index(f"base_guided_{s}") for s in SEEDS]
        np.testing.assert_allclose(rows[:,[0,3,6,9]],z["values"][[0,*ids],:,3].T,atol=1e-3,rtol=1e-5)
    out=folder/"p21_headroom.npz"
    np.savez_compressed(out,projected=rows.astype(np.float32))
    store_json(out.with_suffix(".json"),dict(sha=digest(out),script=digest(Path(__file__)),
        main=digest(folder/"p21_stats.npz"),description="paired development, last six columns privileged"))
    print("PASS 8192, no serving path to oracle; means",rows.mean(0))


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("root",type=Path)
    parser.add_argument("folder",type=Path)
    args=parser.parse_args()
    main(args.root,args.folder)
