"""Post-hoc first-disagreement interventions on existing 20 ms replication trajectories."""
from pathlib import Path
import argparse,json
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from p32_tables import RES,sha,receipt
from p32_replica import CODE,SPEC
from p32_roll import inputs,scenario,get,read,configure,SEEDS,rules,execute,recheck,store_json

VERSION={**CODE,Path(__file__).name:sha(Path(__file__))}
# Start with the receiver, force the donor's first distinct action, resume the receiver.
INTERVENTIONS=[(0,1),(2,3),(4,5),(5,3),(3,5)]


def one(job):
    u,v,idx,j,sid,src,picks,y=job
    configure(SEEDS[sid])
    key=list(SPEC)[idx]
    vals=read(v,key,j);z=get(v,key,j)
    pol=rules(u,v,sid)
    out=[];count=[]
    for r,d in INTERVENTIONS:
        view=inputs(scenario(vals,z,r//2,sid),sid)
        diff=picks[r]!=picks[d]
        ix=np.flatnonzero(diff.any(1))
        result=y[r].copy()
        count.append(len(ix))
        if len(ix):
            step=diff[ix].argmax(1)
            forced=np.column_stack([step,picks[d,ix,step]])
            q=[np.ascontiguousarray(a[ix]) for a in view]
            score,ids,_=execute(v,20,q,pol["six" if r%2 else "inc"],src[ix],force=forced)
            assert (ids[np.arange(len(ix)),step]==forced[:,1]).all()
            before=np.arange(10)[None,:]<step[:,None]
            np.testing.assert_array_equal(ids[before],picks[r,ix][before])
            if r%2==0:np.testing.assert_array_equal(ids,picks[d,ix])
            if j==0 and sid==0:recheck(v/"roots"/key/"dense",q,20,ids,score)
            result[ix]=score.astype("f")
        if r%2==0:np.testing.assert_array_equal(result,y[d])
        out.append(result)
    print("PASS",key,j,sid,count,flush=True)
    return np.stack(out),np.array(count)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("u",type=Path);p.add_argument("v",type=Path)
    p.add_argument("--jobs",type=int,default=10);a=p.parse_args()
    m,z=receipt("replica")
    tasks=[]
    for i in range(3):
        for sid in range(3):
            for j in range(0,256,32):
                sel=slice(j*8,j*8+256)
                tasks.append((a.u,a.v,i,j,sid,z["source"][np.arange(8*j,8*j+256)%72],
                         z["choices"][i,sid,:,sel],z["metrics"][i,sid,:,sel]))
    with ProcessPoolExecutor(a.jobs) as ex:out=list(ex.map(one,tasks))
    vals=np.stack([np.concatenate([a[0] for a in out[i:i+8]],1) for i in range(0,72,8)]).reshape(3,3,5,2048,6)
    counts=np.stack([a[1] for a in out]).sum(0)
    f=a.v/"export/p32_first.npz";assert not f.exists()
    # The first three interventions are exactly the original six-step rows, already published.
    np.savez_compressed(f,metrics=vals[:,:,3:])
    store_json(f.with_suffix(".json"),dict(code=VERSION,hardware=False,sha=sha(f),counts=counts.tolist(),
               swaps=INTERVENTIONS,source=sha(RES/"p32_replica.json")))
    print("PASS all single-correction replays, first swap runs",counts)
