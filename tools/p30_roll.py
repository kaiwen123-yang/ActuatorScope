"""P30D: exact state carry-over and multiple decisions on one independent simulation root."""
from pathlib import Path
import argparse,ctypes as ct,json,subprocess
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from unittest.mock import patch
import numpy as np
import torch
import p19_bench as sim
import p19_reference as ref
import p21_cache as pc
import p26_core as core
from p19_bench import digest,store_json
from p26_train import configure
from p26_model import batch,tensor,SEEDS,slice_data
from p25_prepare import reconstruct
from p27_features import simulate
from p27_model import history
from p28_eval import norm
from p29_fit import infer
from p29_path import update
from p30_features import models,proposals
from p30_roll_input import SEED

SRC=Path(__file__).with_suffix(".cpp")
CODE={f.name:digest(f) for f in (Path(__file__),SRC,pc.HERE/"p11_step.cpp",ref.SOURCE,
       SRC.with_name("p30_features.py"),SRC.with_name("p30_pool.py"),SRC.with_name("p30_roll_input.py"))}
ARMS=[("reference",0,0,0),("once",0,0,1),("fixed",0,0,2),("mean2",0,2,3),
      ("cost2",0,2,4),("mean20",0,20,3),("cost20",0,20,4),("joint2",1,2,4),("joint20",1,20,4)]
HOLDS=(17,34)
FIELDS=["tracking_mrad","max_mrad","peak_iq_A","peak_shaft_Nm","saturation","nonzero","switches"]


@lru_cache(None)
def engine(t):
    so=t/"cache/closed.so"
    if not so.exists():
        subprocess.run(["g++",*sim.FLAGS,"-I",str(pc.HERE),str(SRC),"-o",str(so)],check=True)
        store_json(so.with_suffix(".json"),CODE)
    assert json.loads(so.with_suffix(".json").read_text())==CODE
    g=ct.CDLL(str(so.resolve())).closed30
    g.argtypes=[ct.c_int]*4+[ct.c_void_p]*10;g.restype=None
    return g


def execute(t,hold,age,method,est,plant):
    x,p,w=est
    target,cut,theta,mech,ext=plant
    n=len(x)
    args=[np.ascontiguousarray(v,dtype=float) for v in (x,p,w,target,cut,theta,mech,ext)]
    assert [a.shape for a in args]==[(n,8,19),(n,8,16),(n,8),(n,200),(n,19),(n,16),(n,4),(n,200)]
    assert (method<3 or age in (2,20)) and hold in HOLDS and np.allclose(w.sum(1),1.)
    assert all(np.isfinite(v).all() for v in args)
    out=np.zeros((n,len(FIELDS)));picks=np.full((n,12),255,dtype="u1")
    engine(t)(n,hold,age,method,*(v.ctypes.data for v in args+[out,picks]))
    assert np.isfinite(out).all() and out.min()>=0. and out[:,4].max()<=1.
    return out,picks


def verify_replay(t,plant,hold,y,choices):
    target,cut,truep,mech,external=plant
    n=len(target)
    indexes=choices[:,np.arange(200)//hold]
    du=np.array([0.,-.024,.024,-.055,.055,-.094,.094])
    traj=target[:,np.arange(200)//hold*hold]+du[indexes]
    rows,_,aux=sim.rollout(ref.build(t/"roll/dense/fresh",True),cut,truep,mech,external,
                       traj[:,None],np.zeros((n,1)),64)
    err=rows[:,0,:,4]-target
    truth=np.column_stack([1000.*np.sqrt(np.mean(err**2,1)),1000.*np.abs(err).max(1),
              np.abs(rows[:,0,:,2]).max(1),np.abs(rows[:,0,:,3]).max(1),aux[:,0,:,2].mean(1)])
    np.testing.assert_allclose(y[:,:5],truth,atol=1.e-10,rtol=1.e-9)


@torch.inference_mode()
def initial(x,d,b,root,a,nets):
    bank=proposals(x,b,a["rx"],a["p"],a["extra"])
    v=dict(a,extra=bank["impact_extra"],errors=bank["impact_errors"])
    v["plan"]=np.zeros_like(v["plan"]);v["gain"]=np.zeros_like(v["gain"])
    z=simulate(d,v,5);h=history(dict(v,hist=z["hist"]))
    base=pc.native(root)
    first=reconstruct(base,a["rx"],a["p"])[0]
    out=[]
    for j,net in enumerate(nets):
        w,step,_=infer(net,h,tensor(z["action"]))
        extra=update(v,step.numpy()) if j else v["extra"]
        second=reconstruct(base,a["rx"],extra)[0]
        out.append((np.concatenate([first,second],1),np.concatenate([a["p"],extra],1),norm(w)))
    return out


def one(job):
    x,d,b,c,t,j,sid,check=job
    configure(SEEDS[sid])
    root=t/"roll/dense";core.ROOTS["fresh"]=SEED
    a=batch(root,"fresh",j)
    with patch.dict(sim.SEEDS,dev=(SEED,256)):
        plant=sim.batch("dev",j)
    np.testing.assert_array_equal(plant["u"],a["rx"][:,:,0])
    np.testing.assert_array_equal(plant["ref"],a["ref"])
    n=8 if check else 256
    data=slice_data(a,slice(0,n))
    z=slice_data(plant,slice(0,n))
    tr,cut,_=sim.rollout(ref.build(root/"fresh",True),sim.initial(z["u"]),z["params"],z["mech"],
             z["external"][:,:240],z["u"][:,None],np.zeros((n,1)),64)
    if not check:
        rx=sim.sensors(z,dict(h=tr[:,0]))
        np.testing.assert_array_equal(rx["fresh"][:,0].astype(bool),a["rx"][:,:,4]==0)
    actual=(data["ref"],cut[:,0],z["params"],z["mech"],z["external"][:,240:])
    nets=models(c)[sid]
    parts=[initial(x,d,b,root,slice_data(data,slice(k,k+16)),nets) for k in range(0,n,16)]
    states=[tuple(np.concatenate([r[branch][i] for r in parts]) for i in range(3)) for branch in range(2)]
    results=[];picks=[]
    for hold in HOLDS:
        scores=[];selected=[]
        for name,branch,age,method in ARMS:
            out,actions=execute(t,hold,age,method,states[branch],actual)
            if check or (j==0 and sid==0):verify_replay(t,actual,hold,out,actions)
            scores.append(out);selected.append(actions)
        for k in (2,4,6):np.testing.assert_array_equal(selected[k][:,0],selected[1][:,0])
        if check:
            ext=actual[-1].copy();ext[:,90:]+=.2
            for k in (3,4,6,7):
                _,branch,age,method=ARMS[k]
                _,test=execute(t,hold,age,method,states[branch],(*actual[:-1],ext))
                np.testing.assert_array_equal(test[:,:90//hold+1],selected[k][:,:90//hold+1])
        results.append(np.stack(scores));picks.append(np.stack(selected))
    print("PASS",j,sid,"prefix" if check else "rollout",flush=True)
    return np.stack(results),np.stack(picks)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    for k in ("x","d","b","c","t"):p.add_argument(k,type=Path)
    p.add_argument("--jobs",type=int,default=12);p.add_argument("--check",action="store_true")
    a=p.parse_args()
    engine(a.t)
    jobs=[(a.x,a.d,a.b,a.c,a.t,j,i,a.check) for i in range(3) for j in range(0,256,32)]
    if a.check:one(jobs[0]);raise SystemExit(0)
    with ProcessPoolExecutor(a.jobs) as workers:r=list(workers.map(one,jobs))
    values,picks=[np.stack([np.concatenate([z[k] for z in r[j:j+8]],axis=2) for j in range(0,24,8)]) for k in (0,1)]
    path=a.t/"export/p30_roll.npz"
    assert not path.exists()
    np.savez_compressed(path,values=values.astype("f"),picks=picks)
    store_json(path.with_suffix(".json"),dict(sha=digest(path),code=CODE,seed=SEED,seeds=list(SEEDS),
       arms=[list(v) for v in ARMS],holds=list(HOLDS),fields=FIELDS,hardware=False,
       source=[digest(a.t/"roll/dense/fresh"/f"batch_{j:04d}.json") for j in range(0,256,32)]))
    print("PASS independent finite-horizon receding comparisons",values.shape)
