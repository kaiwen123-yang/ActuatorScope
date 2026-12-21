"""Re-execute every budgeted episode through the causal Stream API, verifying predicted actions."""
import argparse,json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from functools import lru_cache
import numpy as np
from p33_tables import sha,receipt,RES,LOADS
from p33_live import Stream,api,policy33,budget,e,CODE as BASE
from p19_bench import store_json

CODE={**BASE,Path(__file__).name:sha(Path(__file__))}


@lru_cache(None)
def inputs(u,v,z,sid):
    rec=json.loads((RES/"p33_gate.json").read_text())
    return policy33(u,v,z,rec,sid)


def check(job):
    u,v,z,group,key,j,sid,src,actions,total,scores,tick,keep=job
    e.configure(5101)
    work=z if group==0 else z/"fresh"
    root=work/"roots"/key/"dense"
    raw=e.read(work,key,j);state,par,w,target,cut,p,mech,ext=e.inputs(raw,sid)
    # Independent command replay; no labels enter Stream.step.
    t=np.arange(200)//20
    cmd=target[:,20*t]+e.DU[actions[:,t]]
    out,_,aux=e.ctrl.rollout(e.ref.build(root/"fresh",True),cut,p,mech,ext,cmd[:,None],np.zeros((len(p),1)),64)
    err=(out[:,0,:,4]-target)*1000.
    tracking=np.sqrt((err**2).mean(1));current=np.abs(out[:,0,:,2]).max(1);moment=np.abs(out[:,0,:,3]).max(1)
    sat=aux[:,0,:,2].mean(1)
    y=np.stack([tracking+2*current+2*moment+10*sat,tracking,current,moment,sat,np.abs(err).max(1)],1)
    np.testing.assert_array_equal(total,y.astype("f"))
    q=.0002908882086657216
    seen=np.take_along_axis(out[:,0],src.clip(0)[:,:,None],axis=1)
    samples=np.stack([np.rint(seen[:,:,0]/q)*q,np.rint(seen[:,:,2]*100)*.01],2)
    samples[src<0]=0.
    policy=inputs(u,v,z,sid)
    maximum=0.
    for i in range(len(src)):
        with Stream(z,(state[i],par[i],w[i]),target[i],policy) as sim:
            for k,idx in enumerate(src[i]):
                a=sim.step(idx,*samples[i,k])
                assert a==actions[i,k] and (sim.state[2]>=0)==(tick[i]==k),(group,key,j,sid,i,k)
                assert bool(sim.state[0])==(idx>(src[i,k-1] if k else -1))
                if tick[i]==k:
                    maximum=max(maximum,abs(sim.state[3]-scores[i]))
                    assert bool(a!=sim.state[1])==keep[i]
    assert maximum<1.e-8
    return [len(src),int((tick>=0).sum()),int(keep.sum()),maximum]


if __name__=="__main__":
    p=argparse.ArgumentParser()
    for k in ("b","u","v","z"):p.add_argument(k,type=Path)
    p.add_argument("--jobs",type=int,default=10);a=p.parse_args()
    api(a.z)
    m,d=receipt("gate");r,f=receipt("repeat")
    cuts=budget(m)["cuts"]
    clock=e.clocks(a.b,20)
    jobs=[]
    for g,block in enumerate([d,f]):
        for keyid,key in enumerate(LOADS):
            i=keyid+(0 if g else 2)
            for sid in range(3):
                on=block["on"][i,sid];val=block["scores"][i,sid]
                kept=on&(val<cuts[sid])
                ids=block["actions"][i,sid,kept.astype(int),np.arange(2048)]
                total=block["metrics"][i,sid,kept.astype(int),np.arange(2048)]
                for j in range(0,256,32):
                    sl=slice(8*j,8*j+256)
                    jobs.append((a.u,a.v,a.z,g,key,j,sid,clock[np.arange(2048)[sl]%72],
                          ids[sl],total[sl],val[sl],block["tick"][i,sid,sl],kept[sl]))
    rows=[]
    with ProcessPoolExecutor(a.jobs) as pool:
        for i,item in enumerate(pool.map(check,jobs),1):
            rows.append(item)
            if i%8==0:print("PASS",i,"of",len(jobs),flush=True)
    dest=a.z/"export/p33_replay.json";assert not dest.exists()
    store_json(dest,dict(code=CODE,hardware=False,rows=rows,
               inputs={k:sha(RES/f"p33_{k}.json") for k in ("gate","repeat")}))
    print("PASS",np.array(rows).sum(0),np.array(rows)[:,3].max())
