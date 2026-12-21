"""One registered, independent P32 development replication. Reuse frozen weights only."""
import argparse,json
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from unittest.mock import patch
import numpy as np
import p32_inputs as gen
import p32_start as start
import p32_belief as belief
from p32_roll import CODE as MAIN,execute,inputs,SEEDS,rules,read,recheck,configure,scenario,clocks
from p32_tables import RES,sha

SPEC={"r_nominal":(32122103,1.),"r_heavy":(32122103,1.65),"r_shift":(32122104,1.65)}
NAMES=["inc","six","weight_inc","weight_six","joint_inc","joint_six"]
CODE={**MAIN,Path(__file__).name:sha(Path(__file__)),"p32_start.py":sha(Path(start.__file__))}
PLAN=RES.parent/"experiments/phase1/p32_replica_plan.md"
DESIGN=gen.source.design


def design(key,i):
    return DESIGN("shift" if key=="r_shift" else key,i)


def prepare(job):
    x,d,b,c,t,v,key,j=job
    with patch.dict(gen.SPEC,SPEC),patch.object(gen.source,"design",design):
        with patch.dict(gen.source.prep.SETUP,replica32=CODE["p32_replica.py"]):
            gen.build((v,key,j))
        assert start.one(job)==j
        assert belief.build(job)==j
    return j


def one(job):
    u,v,key,j,sid,clock=job
    configure(SEEDS[sid])
    raw=read(v,key,j);z=belief.get(v,key,j)
    src=clock[(8*j+np.arange(256))%72]
    pol=rules(u,v,sid)
    out=[]
    for mode in range(3):
        vals=inputs(scenario(raw,z,mode,sid),sid)
        for name in ("inc","six"):
            y,ids,anc=execute(v,20,vals,pol[name],src)
            if j==sid==0:recheck(v/"roots"/key/"dense",vals,20,ids,y)
            out.append((y.astype("f"),ids,anc))
    print("PASS replicate",key,sid,j,flush=True)
    return [np.stack(col) for col in zip(*out)]


def main(x,d,b,c,t,u,v,jobs):
    assert sha(PLAN)=="e8cca2f8081ab6ea33d6755eda2d9a55f8879b5aee6a1cdb97a2b7b2bee3c171"
    assert json.loads((v/"private/worlds.json").read_text())==json.loads((RES/"p32_world.json").read_text())["models"]
    source=gen.source
    for key in SPEC:
        r=v/"roots"/key/"dense";(r/"fresh").mkdir(exist_ok=True,parents=True);(r/"bank").mkdir(exist_ok=True)
        source.prep.f.r.build(r/"fresh",True);source.prep.pc.native(r/"fresh")
        source.prep.pc.native(r);source.core.library(r)
    tasks=[(x,d,b,c,t,v,k,j) for k in SPEC for j in range(0,256,32)]
    src=clocks(b,20)
    with ProcessPoolExecutor(jobs) as pool:
        assert list(pool.map(prepare,tasks))==[q[-1] for q in tasks]
        print("PASS 512 independent parents, new inputs",flush=True)
        work=[(u,v,k,j,s,src) for k in SPEC for s in range(3) for j in range(0,256,32)]
        rows=list(pool.map(one,work))
    values=[]
    for col in range(3):
        z=np.stack([np.concatenate([row[col] for row in rows[i:i+8]],1) for i in range(0,len(rows),8)])
        values.append(z.reshape(3,3,*z.shape[1:]))
    f=v/"export/p32_replica.npz";assert not f.exists()
    np.savez_compressed(f,metrics=values[0],choices=values[1],anchors=values[2],source=src)
    belief.store_json(f.with_suffix(".json"),dict(code=CODE,sha=sha(f),hardware=False,plan=sha(PLAN),period=20,
       seeds=list(SEEDS),names=NAMES,loads=SPEC,source={k:sha(RES/f"p32_{k}.json") for k in ("world","fork")},
       inputs=[sha(v/"cache"/f"belief_{k}_{j:04d}.json") for k in SPEC for j in range(0,256,32)]))
    print("PASS independent 20 ms replication",values[0].shape)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    for k in ("x","d","b","c","t","u","v"):p.add_argument(k,type=Path)
    p.add_argument("--jobs",type=int,default=12)
    a=p.parse_args();main(a.x,a.d,a.b,a.c,a.t,a.u,a.v,a.jobs)
