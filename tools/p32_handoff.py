"""Measure real-time late arrival of a same-prefix estimate; verify against independent command replay."""
from pathlib import Path
import argparse,ctypes as ct,time,json
import numpy as np
from p25_prepare import integrate
from p32_engine import merged,compile32,SRC,read,inputs,rules,configure,RES
from p32_split import Fast,Handoff,PERIODS,pc,digest
from p32_belief import get,scenario,store_json
from p32_timing import SIGN,tasks,admission,run
from p31_latency import DU,counters

EXTRA=Path(__file__).with_name("p32_catch.cpp")
CODE={**SIGN,EXTRA.name:digest(EXTRA),Path(__file__).name:digest(Path(__file__))}


def api(v,h):
    body=merged(h)+SRC.read_text()+EXTRA.read_text()
    lib=compile32(v,h,"switch",body,CODE)
    p=ct.c_void_p;i=ct.c_int;d=ct.c_double
    lib.begin32.argtypes=[i,d,d]+[p]*6;lib.begin32.restype=p
    lib.end32.argtypes=[p];lib.end32.restype=None
    lib.tick32.argtypes=[p,i,d,d,p];lib.tick32.restype=i
    lib.catch32.argtypes=[p,i]+[p]*5;lib.catch32.restype=i
    return lib


class Switch(Fast):
    def __init__(self,lib,belief,ref,rule):
        self.lib=lib;self.ctx=None
        kind,th,cut,inc,net=rule
        a=[np.ascontiguousarray(q,dtype=float) for q in (inc,net,*belief,ref)]
        if [q.shape for q in a]!=[(1763,),(3395,),(8,19),(8,16),(8,),(200,)]:raise ValueError("shape")
        if not all(np.isfinite(t).all() for t in a) or not np.isin(a[3][:,7],[1,2,3,4]).all():raise ValueError("snapshot")
        self.ctx=self.lib.begin32(kind,th,cut,*(t.ctypes.data for t in a))
        self.out=np.empty(3);self.ptr=self.out.ctypes.data

    def replay(self,actions,src,obs):
        n=len(actions)
        if src.shape!=(n,) or obs.shape!=(n,2):raise ValueError("length")
        args=[np.ascontiguousarray(t,dtype=d) for t,d in zip((actions,src,obs),("u1",np.int32,float))]
        state=np.empty((8,19));w=np.empty(8)
        if self.lib.catch32(self.ctx,n,*(t.ctypes.data for t in [*args,state,w]))!=0:raise ValueError("prefix")
        return state,w


def verify(x,h,snapshot,ref,ids,src,obs,replayed):
    # Separate non-streaming P11 integrator, one full vector of actual commands.
    s,p,w=snapshot;w0=w.copy();c=ref[0];cmd=[]
    if not len(ids):return
    for j,a in enumerate(ids):
        if a!=7:c=ref[j*h]+DU[a]
        cmd.extend([c]*h)
    traj,end,_=integrate(pc.native(x),s,p,np.tile(cmd,(8,1,1)),np.zeros((8,1)))
    last=-1
    for tick,(q,iq) in zip(src,obs):
        if tick<=last:continue
        last=tick
        e=(q-traj[:,0,tick,0])/.003;d=(iq-traj[:,0,tick,1])/.15
        w=(.88*w+.12*w0)/np.sqrt(1.+e**2+d**2);w=w/w.sum()
    np.testing.assert_allclose(replayed[0],end[:,0],rtol=1.e-9,atol=1.e-9)
    np.testing.assert_allclose(replayed[1],w,rtol=1.e-9,atol=1.e-9)


def switch(x,b,u,v,rx,vals,h,pool,pol,snaps):
    lib=api(v,h)
    prior=inputs(read(v,"nominal",0),0)
    inc=rules(u,v,0)["inc"]
    src,obs,expected,_=tasks(v,b,h,prior,inc)
    records=[]
    for i in range(72):
        old=tuple(a[i] for a in prior[:3]);ref=vals[3][i]
        log=[];done=False
        with Fast(v,h,old,ref,inc) as live:
            t=time.perf_counter_ns()
            key=pool.submit(h*1000+i,rx[i])
            for j,idx in enumerate(src[i]):
                release=t+int(1e6*h)*j
                remain=release-time.perf_counter_ns()
                if remain>0:time.sleep(remain*1.e-9)
                start=time.perf_counter_ns()
                r=pool.take(key)
                if r is None:
                    a=live.step(idx,*obs[i,j])
                    assert a==expected[i,j]
                    log.append(a)
                    continue
                new,work,lag=r
                with Switch(lib,new,ref,pol) as revised:
                    t0=time.perf_counter_ns()
                    caught=revised.replay(log,src[i,:j],obs[i,:j])
                    t1=time.perf_counter_ns()
                    pick=revised.step(idx,*obs[i,j])
                    t2=time.perf_counter_ns()
                assert 0<j<len(src[i])
                verify(x,h,new,ref,log,src[i,:j],obs[i,:j],caught)
                for a,q in zip(new,snaps[i]):np.testing.assert_allclose(a,q,atol=2e-6,rtol=2e-6)
                records.append([j,work,lag,(t1-t0)/1.e6,(t2-start)/1.e6,(t2-release)/1.e6,pick,expected[i,j]])
                done=True
                break  # Only pre-switch samples exist for this trajectory.
        if not done:
            _,work,lag=admission(pool,key,snaps,i)
            records.append([-1,work,lag,-1.,-1.,-1.,-1,-1])
    # Check a prefix with an explicit held target too, outside timed sections.
    ids=expected[0,:4].copy();ids[1]=7
    with Switch(lib,snaps[0],vals[3][0],pol) as test:
        z=test.replay(ids,src[0,:4],obs[0,:4])
        verify(x,h,snaps[0],vals[3][0],ids,src[0,:4],obs[0,:4],z)
    out=np.array(records)
    print("PASS same-history",h,"admitted",(out[:,0]>=0).sum(),"over",(out[:,5]>h).sum(),flush=True)
    return out


def main(x,d,b,c,u,v):
    configure(5101)
    raw=read(v,"nominal",0)
    vals=inputs(scenario(raw,get(v,"nominal",0),2,0),0);pol=rules(u,v,0)["whole"]
    f=v/"roots/nominal/dense/fresh/batch_0000.npz"
    assert digest(f)==json.loads(f.with_suffix(".json").read_text())["sha"]
    with np.load(f,allow_pickle=False) as data:rx=data["rx"][:72]
    snaps=[tuple(q[i] for q in vals[:3]) for i in range(72)]
    output={};pre=counters()
    with Handoff(x,d,b,c,v) as pool:
        admission(pool,pool.submit(0,rx[0]),snaps,0)
        for h in PERIODS:
            trial=tasks(v,b,h,vals,pol)
            # Reverse the order used in the original run.
            both,slow,ids=run(pool,100*h,v,h,rx,snaps,pol,vals,trial,True)
            alone,_,again=run(pool,100*h,v,h,rx,snaps,pol,vals,trial,False)
            np.testing.assert_array_equal(ids,again)
            output[f"paced{h}"]=np.stack([alone,both])
            output[f"slow{h}"]=slow;output[f"ids{h}"]=ids;output[f"src{h}"]=trial[0]
        for h in PERIODS:output[f"catch{h}"]=switch(x,b,u,v,rx,vals,h,pool,pol,snaps)
    post=counters()
    path=v/"export/p32_handoff.npz";assert not path.exists()
    np.savez_compressed(path,**output)
    store_json(path.with_suffix(".json"),dict(sha=digest(path),code=CODE,hardware=False,seed=5101,
          timing=digest(RES/"p32_timing.json"),plan=digest(RES.parent/"experiments/phase1/p32_extra_plan.md"),
          fields=["tick","work","producer_ms","replay_ms","switch_ms","response_ms","pick","old"],
          before_after={k:post[k]-pre[k] for k in pre}))
    print("PASS reverse order and in-task handoffs")


if __name__=="__main__":
    p=argparse.ArgumentParser()
    for k in ("x","d","b","c","u","v"):p.add_argument(k,type=Path)
    a=p.parse_args();main(a.x,a.d,a.b,a.c,a.u,a.v)
