"""Extra heavy root after observing the primary experiment. No tuning on its trajectories."""
import argparse,json
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from unittest.mock import patch
import numpy as np
import p31_inputs as spec
import p31_prepare as prep
import p31_control as ctrl
from p31_data import inputs,read
from p31_fit import MODES,SEEDS,digest,store_json,configure

GROUP="replica"
SEED=31122103
RULES=["base","risk","blind","fixed","risk_q20","blind_q20"]
CODE={**ctrl.VERSION,Path(__file__).name:digest(Path(__file__))}
PLAN=Path(__file__).parents[1]/"experiments/phase1/p31_confirm_plan.md"


def prepare(job):
    x,d,b,c,t,u,j=job
    with patch.dict(spec.SPECS,replica=(SEED,1.65)):
        spec.worker((u,GROUP,j))
        return prep.make((x,d,b,c,t,u,GROUP,j))


def one(task):
    u,j,sid=task
    configure(SEEDS[sid])
    raw=read(u,GROUP,j)
    v=inputs(raw,sid)
    nets=ctrl.policy(u,SEEDS[sid])
    receipt=json.loads((u/"private/policy.json").read_text())
    q20=nets.copy()
    for name in ("three","blind"):
        cfg=next(r for r in receipt["models"] if r["seed"]==SEEDS[sid] and r["mode"]==name)
        cut=next(row["cut"] for row in cfg["cal"]["grid"] if row["fraction"]==.2)
        q20[name]=(nets[name][0],cut)
    changed=[r.copy() for r in v]
    sign=1.-2.*(((np.arange(len(v[0]))//8+j)//4)%2)
    changed[-1][:,68:136]+=.3*sign[:,None]
    scores=[];picks=[]
    for group in (v,changed):
        results=[];choices=[];cache={}
        for idx,k in enumerate((2,3,7,8,3,7)):
            policy=nets if idx<4 else q20
            key=(k,ctrl.args_for(k,policy)[2])
            if key not in cache:
                row,ids,_=ctrl.run(u,group,policy,k)
                if j==0 and sid==0:ctrl.replay(u/"roots/replica/dense",group,row,ids)
                cache[key]=row,ids
            row,ids=cache[key]
            results.append(row);choices.append(ids)
        scores.append(np.stack(results));picks.append(np.stack(choices))
    # The control applied at t=68 also predates observation of this load.
    np.testing.assert_array_equal(picks[0][:,:,:5],picks[1][:,:,:5])
    print("PASS replica",sid,j,flush=True)
    return np.stack(scores),np.stack(picks)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    for k in ("x","d","b","c","t","u"):p.add_argument(k,type=Path)
    p.add_argument("--jobs",type=int,default=8)
    a=p.parse_args()
    root=a.u/"roots"/GROUP/"dense"
    (root/"fresh").mkdir(parents=True,exist_ok=True);(root/"bank").mkdir(exist_ok=True)
    spec.prep.f.r.build(root/"fresh",True);spec.prep.pc.native(root/"fresh");spec.prep.pc.native(root);spec.core.library(root)
    with ProcessPoolExecutor(a.jobs) as pool:
        pre=list(pool.map(prepare,[(a.x,a.d,a.b,a.c,a.t,a.u,j) for j in range(0,256,32)]))
        assert pre==list(range(0,256,32))
        jobs=[(a.u,j,k) for k in range(3) for j in range(0,256,32)]
        out=list(pool.map(one,jobs))
    vals,picks=[np.stack([np.concatenate([v[k] for v in out[i:i+8]],axis=2)
                 for i in (0,8,16)],axis=1) for k in (0,1)]
    f=a.u/"export/p31_confirm.npz";assert not f.exists()
    np.savez_compressed(f,metrics=vals.astype("f"),choices=picks)
    store_json(f.with_suffix(".json"),dict(sha=digest(f),code=CODE,hardware=False,seed=SEED,
          seeds=list(SEEDS),models=RULES,plan=digest(PLAN),fitted=digest(a.u/"private/policy.json"),
          source=[digest(a.u/"cache"/f"replica_{j:04d}.json") for j in range(0,256,32)]))
    print("PASS paired heavy and load-pulse arms",vals.shape)
