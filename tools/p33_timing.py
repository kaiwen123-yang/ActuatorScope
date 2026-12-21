"""Continuous 20 ms software scheduling across independent 200 ms tasks, with matched choices."""
import argparse,time,os,multiprocessing as mp,hashlib,json
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from p31_stream import estimate
from p29_fit import load as prior
from p31_latency import counters
from p33_live import Stream,api,policy33,budget,e,sha,CODE
from p33_tables import receipt,RES
from p19_bench import store_json

SIGN={**CODE,Path(__file__).name:sha(Path(__file__))}
N=72


def init(x,d,b,c):
    global WORK
    e.configure(5101)
    net,r=prior(c,"vote_value",5101)
    assert r in json.loads((RES/"p29_joint.json").read_text())["models"]
    WORK=(x,d,b,net)


def slow(epoch,raw):
    x,d,b,net=WORK
    sig=hashlib.sha256(raw.tobytes()).digest()
    start=time.perf_counter_ns()
    state=estimate(x,d,b,raw,net)
    return epoch,sig,state,(time.perf_counter_ns()-start)/1e6


def collect(z,b,u,v,count=N):
    rec,out=receipt("gate")
    raw=e.read(z,"nominal",0);vals=e.inputs(raw,0,slice(0,count))
    with np.load(z/"roots/nominal/dense/fresh/batch_0000.npz",allow_pickle=False) as data:
        rx=data["rx"][:count]
    pol=policy33(u,v,z,rec,0)
    src=e.clocks(b,20)[np.arange(count)%72]
    kept=out["on"][2,0,:count]&(out["scores"][2,0,:count]<pol[2])
    ix=np.arange(count)
    ids=out["actions"][2,0,kept.astype(int),ix]
    perf=out["metrics"][2,0,kept.astype(int),ix]
    # Reconstruct independently with double-precision P19. Published metrics are float32.
    target,cut,p,mech,ext=vals[3:]
    offset=np.arange(200)//20
    cmd=target[:,20*offset]+e.DU[ids[:,offset]]
    traj,_,aux=e.ctrl.rollout(e.ref.build(z/"roots/nominal/dense/fresh",True),cut,p,mech,ext,
                              cmd[:,None],np.zeros((count,1)),64)
    err=1.e3*(traj[:,0,:,4]-target)
    y=np.stack([np.sqrt((err**2).mean(1)),np.abs(traj[:,0,:,2]).max(1),np.abs(traj[:,0,:,3]).max(1),
                aux[:,0,:,2].mean(1),np.abs(err).max(1)],1)
    np.testing.assert_array_equal(y.astype("f"),perf[:,1:])
    samples=np.take_along_axis(traj[:,0],src.clip(0)[:,:,None],axis=1)
    q=.0002908882086657216
    obs=np.stack([q*np.rint(samples[:,:,0]/q),np.rint(samples[:,:,2]*100.)*.01],2)
    obs[src<0]=0.
    states=[tuple(a[i] for a in vals[:3]) for i in range(count)]
    return rx,states,target,src,obs,ids,pol,out["scores"][2,0,:count],out["tick"][2,0,:count]


def checks(z,data):
    rx,states,target,src,obs,ids,pol,scores,ticks=data
    for i,snap in enumerate(states):
        with Stream(z,snap,target[i],pol) as fast:
            for j,index in enumerate(src[i]):
                action=fast.step(index,*obs[i,j])
                assert action==ids[i,j] and (fast.state[2]>=0)==(ticks[i]==j)
                if ticks[i]==j:np.testing.assert_allclose(fast.state[3],scores[i],atol=1.e-9)
    with Stream(z,states[0],target[0],pol) as live:
        for bad in (0,-2,.2,200):
            try:live.step(bad)
            except ValueError:continue
            raise AssertionError("invalid feedback")
        live.step();live.step(15,.03,.25);assert live.state[0]==1
        live.step(15,.03,.25);assert live.state[0]==0
    print("PASS online risk, prefix and duplicate controls",len(states))


def measure(z,data,pool):
    rx,states,target,src,obs,ids,pol,_,_=data
    log=np.empty((N,10,4));choices=np.empty_like(ids)
    details=[]
    stamps=[hashlib.sha256(q.tobytes()).digest() for q in rx]
    periodic=time.perf_counter_ns();future=None
    for i in range(N):
        base=periodic+200000000*i
        wait=base-time.perf_counter_ns()
        if wait>0:time.sleep(wait/1e9)
        snapshot=states[i]
        if pool is not None:
            if future is not None:
                ready=future.done()
                epoch,sig,snapshot,ms=future.result()
                assert epoch==i and sig==stamps[i]
                details.append([ready,ms,(time.perf_counter_ns()-base)/1e6])
            if i+1<N:future=pool.submit(slow,i+1,rx[i+1])
        with Stream(z,snapshot,target[i],pol) as fast:
            opened=time.perf_counter_ns()
            for j,tick in enumerate(src[i]):
                release=base+20000000*j
                left=release-time.perf_counter_ns()
                if left>0:time.sleep(left/1e9)
                t0=time.perf_counter_ns()
                pick=fast.step(tick,*obs[i,j])
                t1=time.perf_counter_ns()
                choices[i,j]=pick
                log[i,j]=[(t0-release)/1e6,(t1-t0)/1e6,(t1-release)/1e6,(opened-base)/1e6]
                assert pick==ids[i,j],(i,j,pick,ids[i,j])
    print("PASS clock",bool(pool),np.quantile(log[:,:,2],[.5,.99,1]),(log[:,:,2]>20).sum(),flush=True)
    return log,np.asarray(details),choices


def main(x,d,b,c,u,v,z,tag):
    e.configure(5101);api(z)
    data=collect(z,b,u,v);checks(z,data)
    with ProcessPoolExecutor(1,mp_context=mp.get_context("spawn"),initializer=init,initargs=(x,d,b,c)) as pool:
        first=pool.submit(slow,0,data[0][0]).result()
        for q,r in zip(first[2],data[1][0]):np.testing.assert_allclose(q,r,rtol=1e-6,atol=1e-6)
        env=counters()
        out={}
        for mode in (("serial","async") if tag=="busy" else ("async","serial")):
            resp,stats,ids=measure(z,data,pool if mode=="async" else None)
            out[mode]=resp
            if mode=="async":out.update(handoffs=stats,choices=ids)
        end=counters()
    f=z/"export"/f"p33_{tag}.npz";assert not f.exists()
    np.savez_compressed(f,**out)
    store_json(f.with_suffix(".json"),dict(sha=sha(f),code=SIGN,hardware=False,tag=tag,source=sha(RES/"p33_gate.json"),
        quota={k:end[k]-env[k] for k in end if k in env},nice=os.nice(0),first_compute_ms=first[-1]))
    print("PASS",tag,"all clocks")


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    for k in ("x","d","b","c","u","v","z"):cli.add_argument(k,type=Path)
    cli.add_argument("--tag",choices=("busy","after"),required=True)
    a=cli.parse_args();main(a.x,a.d,a.b,a.c,a.u,a.v,a.z,a.tag)
