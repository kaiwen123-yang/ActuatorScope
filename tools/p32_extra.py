"""Frozen, paired parameter/posterior interventions and censored-clock stress."""
import argparse,json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
from p32_roll import ARMS,CODE as ORIG,SPEC,scenario,get,SEEDS,configure,execute,rules,inputs,read,recheck
from p32_tables import receipt,ROOT,RES,sha
from p19_bench import store_json

CODE={**ORIG,Path(__file__).name:sha(Path(__file__))}
PLAN=ROOT/"experiments/phase1/p32_extra_plan.md"
ARM_IDS=[1,2,3,6,8,9]


def evaluate(task):
    u,v,key,j,sid,h,src,drop,mode=task
    configure(SEEDS[sid])
    z=get(v,key,j);raw=read(v,key,j)
    policy=rules(u,v,sid)
    index=(8*j+np.arange(256))%72
    # Include a control row per block, even if no loss occurs on that row.
    if mode=="swap":sub=np.arange(256)
    else:
        hit=drop[index].any(1)
        sub=np.union1d(np.where(hit)[0],np.where(~hit)[0][:1])
    records=[]
    settings=[(1,2,"base"),(2,1,"base")] if mode=="swap" else [(ARMS[k][1],ARMS[k][1],ARMS[k][2]) for k in ARM_IDS]
    for w,p,name in settings:
        b=scenario(raw,z,p,sid)
        b["weights"]=scenario(raw,z,w,sid)["weights"]
        x=[np.ascontiguousarray(q[sub]) for q in inputs(b,sid)]
        ids=index[sub]
        y,pick,base=execute(v,h,x,policy[name],src[ids],drop[ids])
        if j==0 and sid==0:recheck(v/"roots"/key/"dense",x,h,pick,y)
        records.append((y.astype("f"),pick,(pick!=base).sum(-1).astype("u1")))
    print("PASS",mode,h,key,sid,j,len(sub),flush=True)
    return sub,[np.stack(a) for a in zip(*records)]


def main(u,v,jobs,mode):
    h=20 if mode=="measured20" else 17
    m,ref=receipt(f"due{h}")
    src=ref["source"]
    drop=ref["late"].copy()
    sources={f"p32_due{h}":sha(RES/f"p32_due{h}.json")}
    if mode=="historical":
        f=RES/"p31_post.npz";assert sha(f)==json.loads(f.with_suffix(".json").read_text())["sha"]
        with np.load(f,allow_pickle=False) as z:drop=(z["timing"][:,:,2]>17).astype("u1")
        sources["p31_post"]=sha(f.with_suffix(".json"))
    if mode=="measured20":
        _,t=receipt("timing")
        assert not (t["paced17"][1,:,:,2]>17.).any()
        drop=(t["paced20"][1,:,:,2]>20.).astype("u1")
        sources["p32_timing"]=sha(RES/"p32_timing.json")
    if mode=="swap":
        shape=(3,3,2,2048)
        y=np.full((*shape,6),np.nan,"f");ids=np.full((*shape,src.shape[1]),255,"u1");changes=np.zeros(shape,"u1")
        names=["weight_with_joint_physics","joint_with_fixed_physics"]
    else:
        y=ref["metrics"][:,:,ARM_IDS].copy();ids=ref["choices"][:,:,ARM_IDS].copy()
        changes=(ids!=ref["anchors"][:,:,ARM_IDS]).sum(-1).astype("u1")
        names=[m["names"][i] for i in ARM_IDS]
    tasks=[(u,v,k,j,s,h,src,drop,mode) for k in SPEC for s in range(3) for j in range(0,256,32)]
    checks=0;solved=0
    with ProcessPoolExecutor(jobs) as pool:
        for job,(sub,(r,pick,n)) in zip(tasks,pool.map(evaluate,tasks)):
            _,_,key,j,sid,*_=job
            i=list(SPEC).index(key);a=8*j+sub
            if mode!="swap":
                mask=~drop[a%72].any(-1)
                np.testing.assert_array_equal(y[i,sid][:,a[mask]],r[:,mask])
                np.testing.assert_array_equal(ids[i,sid][:,a[mask]],pick[:,mask])
                checks+=int(mask.sum())*len(names)
            y[i,sid][:,a]=r;ids[i,sid][:,a]=pick;changes[i,sid][:,a]=n
            solved+=len(sub)*len(names)
    assert np.isfinite(y).all() and ids.max()<=7
    assert ((ids==7)==drop[None,None,None,np.arange(2048)%72]).all()
    f=v/"export"/f"p32_{mode}.npz";assert not f.exists()
    # Archive only changed rows for timed interventions. Unchanged trajectories stay in due17/20.
    sub=np.arange(2048) if mode=="swap" else np.flatnonzero(drop[np.arange(2048)%72].any(1))
    np.savez_compressed(f,metrics=y[:,:,:,sub],choices=ids[:,:,:,sub],changes=changes[:,:,:,sub],
                        index=sub,late=drop)
    store_json(f.with_suffix(".json"),dict(code=CODE,sha=sha(f),period=h,trial=mode,hardware=False,seeds=list(SEEDS),
               names=names,sources=sources,plan=sha(PLAN),checks=checks,solved=solved))
    print("PASS",mode,"replays",solved,"unchanged controls",checks)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("u",type=Path);p.add_argument("v",type=Path)
    p.add_argument("--jobs",type=int,default=6);p.add_argument("--mode",choices=("swap","historical","measured20"),required=True)
    a=p.parse_args();main(a.u,a.v,a.jobs,a.mode)
