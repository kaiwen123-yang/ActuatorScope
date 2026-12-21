"""Secondary two-cohort rollouts with fixed penalties. Uses no choices or labels of the pair-loss study."""
from concurrent.futures import ProcessPoolExecutor
from unittest.mock import patch
from pathlib import Path
import argparse
import numpy as np
import p30_roll as r
from p30_effort import engine,CODE
from p30_pair_input import ROOTS
from p19_bench import digest,store_json

ARMS=[("track2",0,2,4),("combo2",0,2,9),("track20",0,20,4),("combo20",0,20,9)]
SIG={**CODE,**{k:digest(Path(__file__).with_name(k)) for k in ("p30_effort_repeat.py","p30_pair_input.py")}}


def one(job):
    x,d,b,c,t,k,j=job
    r.configure(5101)
    root=t/"pair"/k/"dense"
    seed=ROOTS[k]
    r.core.ROOTS["fresh"]=seed
    a=r.batch(root,"fresh",j)
    with patch.dict(r.sim.SEEDS,dev=(seed,256)):
        z=r.sim.batch("dev",j)
    np.testing.assert_array_equal(z["u"],a["rx"][:,:,0])
    np.testing.assert_array_equal(z["ref"],a["ref"])
    tr,cut,_=r.sim.rollout(r.ref.build(root/"fresh",True),r.sim.initial(z["u"]),z["params"],z["mech"],
             z["external"][:,:240],z["u"][:,None],np.zeros((256,1)),64)
    packet=r.sim.sensors(z,dict(h=tr[:,0]))
    np.testing.assert_array_equal(packet["fresh"][:,0].astype(bool),a["rx"][:,:,4]==0)
    plant=(a["ref"],cut[:,0],z["params"],z["mech"],z["external"][:,240:])
    outputs=[];decisions=[]
    for sid,models in enumerate(r.models(c)):
        # Same set of worlds for both estimated losses and both feedback ages.
        banks=[r.initial(x,d,b,root,r.slice_data(a,slice(i,i+16)),models[:1])[0] for i in range(0,256,16)]
        state=tuple(np.concatenate([v[col] for v in banks]) for col in range(3))
        vals=[];selected=[]
        with patch.object(r,"engine",engine):
            for name,_,age,method in ARMS:
                y,p=r.execute(t/"effort",17,age,method,state,plant)
                if j==0 and sid==0:r.verify_replay(t,plant,17,y,p)
                vals.append(y);selected.append(p)
        np.testing.assert_array_equal(selected[0][:,0],selected[2][:,0])
        np.testing.assert_array_equal(selected[1][:,0],selected[3][:,0])
        outputs.append(np.stack(vals));decisions.append(np.stack(selected))
    print("PASS",k,j,flush=True)
    return np.stack(outputs),np.stack(decisions)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    for k in ("x","d","b","c","t"):p.add_argument(k,type=Path)
    p.add_argument("--jobs",type=int,default=8)
    a=p.parse_args()
    jobs=[(a.x,a.d,a.b,a.c,a.t,k,j) for k in ROOTS for j in range(0,256,32)]
    with ProcessPoolExecutor(a.jobs) as pool:z=list(pool.map(one,jobs))
    v,choices=[np.stack([np.concatenate([t[i] for t in z[j:j+8]],2) for j in (0,8)]) for i in (0,1)]
    f=a.t/"export/p30_repeat.npz"
    assert not f.exists()
    np.savez_compressed(f,values=v.astype("f"),picks=choices)
    store_json(f.with_suffix(".json"),dict(sha=digest(f),code=SIG,roots=ROOTS,
               seeds=list(r.SEEDS),arms=[t[0] for t in ARMS],fields=r.FIELDS,hardware=False,
               plan=digest(Path(__file__).parents[1]/"experiments/phase1/p30_effort_repeat_plan.md")))
    print("PASS two held-out effort comparisons",v.shape)
