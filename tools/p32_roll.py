"""Paired, independent closed loops on fresh matched loads and transmission shift."""
import argparse,json
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from p32_engine import VERSION,execute,read,recheck,inputs,SEEDS,configure,rules,clocks,RES,digest,PERIODS
from p32_belief import SPEC,scenario,get,store_json

ARMS=[("prior",0,"base"),("weight",1,"base"),("joint",2,"base"),("inc",0,"inc"),
      ("three",0,"three"),("six",0,"six"),("whole",0,"whole"),("repeat",0,"repeat"),
      ("weight_whole",1,"whole"),("joint_whole",2,"whole")]
FIELDS=["total","track","peak_iq","peak_shaft","saturation","max_error"]
CODE={**VERSION,Path(__file__).name:digest(Path(__file__))}


def one(job):
    u,v,key,j,sid,h,clock,miss,trial=job
    configure(SEEDS[sid])
    raw=read(v,key,j)
    z=get(v,key,j)
    arms=ARMS if trial=="due" else [ARMS[i] for i in (1,2,3,6,8,9)]
    policies=rules(u,v,sid);ix=(j*8+np.arange(256))%72
    src=clock[ix];late=miss[ix]
    sims=[inputs(scenario(raw,z,r,sid),sid) for r in range(3)]
    out=[]
    for name,idx,rule in arms:
        y,a,b=execute(v,h,sims[idx],policies[rule],src,late)
        if j==sid==0:recheck(v/"roots"/key/"dense",sims[idx],h,a,y)
        out.append((y,a,b))
    print("PASS",trial,key,h,sid,j,flush=True)
    return tuple(np.stack([z[k] for z in out]) for k in range(3))


def main(b,u,v,jobs,trial):
    pre=json.loads((RES/"p32_world.json").read_text())
    assert pre["inputs"]==[digest(v/"cache"/f"belief_{k}_{j:04d}.json") for k in SPEC for j in range(0,256,32)]
    with ProcessPoolExecutor(jobs) as ex:
        for h in PERIODS:
            tag=f"p32_{trial}{h}"
            path=v/"export"/(tag+".npz")
            assert not path.exists()
            src=clocks(b,h)
            miss=np.zeros_like(src,dtype="u1")
            if trial!="due":
                timing=RES/"p32_timing.npz"
                assert digest(timing)==json.loads(timing.with_suffix(".json").read_text())["sha"]
                with np.load(timing,allow_pickle=False) as f:miss=(f[f"paced{h}"][1,:,:,2]>h).astype("u1")
                assert miss.shape==src.shape
            tasks=[(u,v,k,j,sid,h,src,miss,trial) for k in SPEC for sid in range(3) for j in range(0,256,32)]
            rows=list(ex.map(one,tasks))
            vals=[]
            for col in range(3):
                z=np.stack([np.concatenate([row[col] for row in rows[i:i+8]],1) for i in range(0,len(rows),8)])
                vals.append(z.reshape(3,3,*z.shape[1:]))
            y,a,base=vals
            np.savez_compressed(path,metrics=y.astype("f"),choices=a,anchors=base,source=src,late=miss)
            tags=["world","fork"]+([] if trial=="due" else ["timing"])
            names=[t[0] for t in ARMS]
            if trial!="due":names=[names[i] for i in (1,2,3,6,8,9)]
            store_json(path.with_suffix(".json"),dict(code=CODE,sha=digest(path),period=h,trial=trial,hardware=False,
                inputs={k:digest(RES/f"p32_{k}.json") for k in tags},names=names,fields=FIELDS,loads=list(SPEC),
                seeds=list(SEEDS)))
            print("PASS",tag,y.shape,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    for k in ("b","u","v"):p.add_argument(k,type=Path)
    p.add_argument("--trial",choices=("due","stress"),required=True)
    p.add_argument("--jobs",type=int,default=12)
    a=p.parse_args();main(a.b,a.u,a.v,a.jobs,a.trial)
