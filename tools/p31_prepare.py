"""Prepare startup beliefs from arrived observations; compute true simulator cut separately."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import argparse,json,time
import numpy as np
import torch
import p19_bench as sim
import p19_reference as ref
from p19_bench import digest,store_json
from p26_model import batch,slice_data,SEEDS
from p26_train import configure
from p30_roll import initial,models
from p31_inputs import where,truth,OLD,SPECS
from p26_score import RES

HERE=Path(__file__).resolve().parent
CODE={k:digest(HERE/k) for k in ("p31_inputs.py","p31_prepare.py","p30_roll.py","p30_features.py",
      "p30_pool.py","p29_fit.py","p29_path.py")}
CODE.update({ref.SOURCE.name:digest(ref.SOURCE),"p19_bench.py":digest(Path(sim.__file__))})
SOURCE=digest(RES/"p29_joint.json")


def make(job):
    x,d,b,c,t,u,name,j=job
    configure(5101)
    root=where(t,u,name)
    while not (root/"bank"/f"fresh_{j:04d}.json").exists():
        if name not in SPECS or (u/"logs/generate.exit").exists():raise RuntimeError("missing initial history")
        time.sleep(4)
    path=u/"cache"/f"{name}_{j:04d}.npz"
    cfg=dict(code=CODE,source=SOURCE,seeds=list(SEEDS),root=name,start=j,
             history=digest(root/"fresh"/f"batch_{j:04d}.json"))
    if path.with_suffix(".json").exists():
        assert json.loads(path.with_suffix(".json").read_text())==dict(cfg=cfg,sha=digest(path))
        return j
    a=batch(root,"fresh",j)
    nets=models(c)
    packed=[]
    for i in range(0,256,16):
        part=slice_data(a,slice(i,i+16))
        # One common vote bank, three posterior seeds; no control trajectories in this initializer.
        z=initial(x,d,b,root,part,[nets[0][0]])
        from p30_pool import proposals
        from p27_model import history
        from p27_features import simulate
        from p28_eval import norm
        from p26_model import tensor
        from p29_fit import infer
        pool=proposals(x,b,part["rx"],part["p"],part["extra"])
        v=dict(part,extra=pool["impact_extra"],errors=pool["impact_errors"],
               plan=np.zeros_like(part["plan"]),gain=np.zeros_like(part["gain"]))
        s=simulate(d,v,5)
        h=history(dict(v,hist=s["hist"]))
        with torch.inference_mode():w=np.stack([norm(infer(pair[0],h,tensor(s["action"]))[0]) for pair in nets])
        np.testing.assert_array_equal(w[0],z[0][2])
        packed.append((z[0][0],z[0][1],w))
    state=np.concatenate([v[0] for v in packed])
    par=np.concatenate([v[1] for v in packed])
    weights=np.concatenate([v[2] for v in packed],1)
    np.testing.assert_allclose(weights.sum(-1),1.)
    # No hidden parameters are used until this point.
    plant=truth(name,j)
    np.testing.assert_array_equal(plant["u"],a["rx"][:,:,0])
    np.testing.assert_array_equal(plant["ref"],a["ref"])
    tr,cut,_=sim.rollout(ref.build(root/"fresh",True),sim.initial(plant["u"]),plant["params"],
       plant["mech"],plant["external"][:,:240],plant["u"][:,None],np.zeros((256,1)),64)
    pkt=sim.sensors(plant,dict(h=tr[:,0]))
    valid=pkt["fresh"][:,0].astype(bool)
    np.testing.assert_array_equal(valid,a["rx"][:,:,4]==0)
    xy=pkt["counts"][:,0]*np.array([sim.RES[0],.01])
    np.testing.assert_allclose(a["rx"][:,:,[1,5]][valid],xy[valid],atol=1.e-10)
    np.savez(path,state=state,par=par,weights=weights,reference=a["ref"],cut=cut[:,0],
             truep=plant["params"],mech=plant["mech"],external=plant["external"][:,240:])
    store_json(path.with_suffix(".json"),dict(cfg=cfg,sha=digest(path)))
    print(name,j,flush=True)
    return j


def read(u,name,j):
    path=u/"cache"/f"{name}_{j:04d}.npz"
    rec=json.loads(path.with_suffix(".json").read_text())
    cfg=rec["cfg"]
    assert cfg["code"]==CODE and cfg["source"]==SOURCE and cfg["root"]==name and cfg["start"]==j
    assert rec["sha"]==digest(path)
    with np.load(path,allow_pickle=False) as a:return {k:a[k] for k in a.files}


if __name__=="__main__":
    p=argparse.ArgumentParser()
    for k in ("x","d","b","c","t","u"):p.add_argument(k,type=Path)
    p.add_argument("--jobs",type=int,default=6);p.add_argument("--part",choices=("old","new","check"))
    a=p.parse_args()
    keys=OLD if a.part!="new" else SPECS
    tasks=[(a.x,a.d,a.b,a.c,a.t,a.u,k,j) for k in keys for j in range(0,256,32)]
    if a.part=="check":make(tasks[0]);raise SystemExit
    with ProcessPoolExecutor(a.jobs) as pool:assert list(pool.map(make,tasks))==[t[-1] for t in tasks]
    print("PASS",a.part,len(tasks))
