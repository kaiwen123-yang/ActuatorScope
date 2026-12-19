"""Post-hoc within-checkpoint intervention. No label may reach the model."""
from pathlib import Path
import json
import argparse
import numpy as np
from p15_tables import OUT,hash_file,table,intervals

SIZES=("1440k","14400k")
SEEDS=(5101,5102,5103)
CASES=("intact","memory_zero","state_prior","prior_weight","no_route","shift_route","no_sign","uniform")
TAGS={"state_prior":"no_state","prior_weight":"frozen","no_route":"plain","shift_route":"shift",
      "no_sign":"no_sign","uniform":"uniform"}
FIELDS=("position","effect","state","param","energy","spread","regret")


def compute(panel):
    import torch
    from p15_eval import materialize,restore,MODELS,WORK,evaluate,FIELDS as ALL
    from p11_dag import locked,record,now
    folder=WORK/"paths"/panel
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32=False
    meta=json.loads((OUT/"p15_model_receipt.json").read_text())
    with locked(folder),torch.inference_mode():
        blocks=materialize(panel)
        data=[];pick=[]
        for size in SIZES:
            for seed in SEEDS:
                name=f"{size}_fork_{seed}"
                path=folder/f"{name}.npz"
                marker=path.with_suffix(".done")
                locked_weights=meta["models"]["base_"+name]["checkpoint"]
                tag=dict(source=hash_file(Path(__file__)),weights=locked_weights,exit=0)
                if marker.is_file():
                    assert json.loads(marker.read_text())==dict(tag,sha=hash_file(path))
                    with np.load(path,allow_pickle=False) as z:
                        data.append(z["metrics"])
                        pick.append(z["chosen"])
                    continue
                net,info=restore(MODELS/name)
                assert info["checkpoint"]==locked_weights
                all_values=[];all_actions=[]
                for case in CASES:
                    record(folder/"heartbeat.json",dict(method=name,case=case,updated=now()))
                    net.kind=TAGS.get(case,"fork")
                    handle=None
                    if case=="memory_zero":
                        handle=net.memory.register_forward_hook(lambda module,args,out:torch.zeros_like(out))
                    outputs=[evaluate(net,entry) for entry in blocks]
                    if handle is not None:
                        handle.remove()
                    metrics,actions=[torch.cat(tmp).cpu().numpy() for tmp in zip(*outputs)][:2]
                    all_values.append(metrics[:,[ALL.index(k) for k in FIELDS]].reshape(-1,8,len(FIELDS)).mean(1))
                    all_actions.append(actions.astype("u1"))
                data.append(np.stack(all_values))
                pick.append(np.stack(all_actions))
                np.savez(path,metrics=data[-1],chosen=pick[-1])
                record(marker,dict(tag,sha=hash_file(path)))
                print(panel,name,flush=True)
        file=OUT/f"p15_paths_{panel}.npz"
        np.savez_compressed(file,values=np.stack(data),chosen=np.stack(pick))
        record(folder/"complete.json",dict(exit=0,output=hash_file(file)))


def score(write):
    rows=[];pairs=[]
    for p,n in (("repeat",256),("shift",128)):
        with np.load(OUT/f"p15_{p}_stats.npz",allow_pickle=False) as f:
            labels=f["labels"].tolist()
            actual=f["actual"];picks=f["picks"]
            v=f["values"][:,:,[f["fields"].tolist().index(k) for k in FIELDS]]
        with np.load(OUT/f"p15_paths_{p}.npz",allow_pickle=False) as f:
            val=f["values"];act=f["chosen"]
        assert val.shape==(6,8,n,len(FIELDS)) and act.shape==(6,8,n*8)
        assert act.max()<49 and np.isfinite(val).all()
        regret=actual[np.arange(n*8),act]-actual.min(1)
        np.testing.assert_allclose(regret.reshape(6,8,n,8).mean(3),val[:,:,:,6],atol=1.e-8,rtol=0)
        for i,size in enumerate(SIZES):
            for j,seed in enumerate(SEEDS):
                k=labels.index(f"base_{size}_fork_{seed}")
                np.testing.assert_array_equal(act[3*i+j,0],picks[k])
                np.testing.assert_allclose(val[3*i+j,0],v[k],atol=1.e-6,rtol=1.e-6)
            sl=slice(i*3,i*3+3)
            avg=val[sl].mean(0)
            delta=(avg-avg[:1]).transpose(1,0,2)
            ci=intervals(delta)
            for j,key in enumerate(CASES):
                change=act[sl,j]!=act[sl,0]
                rows.append(dict(panel=p,size=size,case=key,parents=n,seeds=3,decisions=n*8*3,
                    changed=int(change.sum()),changed_first=int((act[sl,j]//7!=act[sl,0]//7).sum()),
                    **dict(zip(FIELDS,avg[j].mean(0)))))
                if j==0:
                    continue
                for k,metric in enumerate(FIELDS):
                    diff=delta[:,j,k]
                    pairs.append(dict(panel=p,size=size,case=key,metric=metric,parents=n,mean=diff.mean(),
                      low=ci[0,j,k],high=ci[1,j,k],better=int((diff< -1.e-8).sum()),worse=int((diff>1.e-8).sum())))
    table("paths_summary",rows,write)
    table("paths_pairs",pairs,write)


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("--panel",choices=("repeat","shift"))
    cli.add_argument("--write",action="store_true")
    a=cli.parse_args()
    if a.panel:
        compute(a.panel)
    else:
        score(a.write)
