"""D57 wall and thread CPU timing, no controller or simulated plant inside the hot clock."""
import argparse,json,os,time,platform
from pathlib import Path
import torch
import numpy as np
import p19_bench as sim
import p19_reference as ref
from p19_bench import digest,store_json
from p26_train import configure
from p26_predict import KEYS
import p30_predict as old
from p31_data import inputs
from p31_prepare import read
from p31_inputs import where
from p31_control import run,policy,timed
from p31_stream import Stream,api,estimate,SIGN,models

CODE={**SIGN,Path(__file__).name:digest(Path(__file__))}
DU=np.array([0.,-.024,.024,-.055,.055,-.094,.094])


def counters():
    f=Path("/sys/fs/cgroup/cpu.stat")
    return {r.split()[0]:int(r.split()[1]) for r in f.read_text().splitlines()}


def measure(fn,*args):
    wall=time.perf_counter_ns();cpu=time.thread_time_ns()
    result=fn(*args)
    elapsed=time.thread_time_ns()-cpu;total=time.perf_counter_ns()-wall
    return result,[total*1.e-6,elapsed*1.e-6]


def arrivals(root,v,ids,age):
    n=len(ids)
    schedule=np.arange(200)//17
    cmd=v[3][:,17*schedule]+DU[ids[:,schedule]]
    y,_,_=sim.rollout(ref.build(root/"fresh",True),v[4],v[5],v[6],v[7],cmd[:,None],np.zeros((n,1)),64)
    readings=np.zeros((n,12,3))
    for j in range(12):
        src=17*j-age
        readings[:,j,0]=max(-1,src)
        if src>=0:
            step=.0002908882086657216
            readings[:,j,1]=np.rint(y[:,0,src,0]/step)*step
            readings[:,j,2]=np.rint(y[:,0,src,2]*100.)*.01
    return readings


def initialize(x,d,b,u,sample,model,pol):
    est=estimate(x,d,b,sample["rx"],model)
    with Stream(u,est,sample["ref"],pol,"risk") as controller:return controller.step()


def bench(a):
    configure(5101)
    torch.set_num_interop_threads(1)
    root=where(a.t,a.u,"nominal")
    pol=policy(a.u,5101)
    model=models(a.c)[0][0]
    prior=old.get(a.c,a.t,5101)
    api(a.u)
    raw=read(a.u,"nominal",0)
    v=inputs(raw,0)
    f=root/"fresh/batch_0000.npz"
    with np.load(f,allow_pickle=False) as x:samples=[{k:x[k][i] for k in KEYS} for i in range(256)]
    descriptors={}
    measured={}
    start=counters()
    descriptors["nice"]=os.nice(0)
    descriptors["cpu_model"]=next(q.split(":",1)[1].strip() for q in Path("/proc/cpuinfo").read_text().splitlines()
                 if q.startswith("model name"))
    descriptors["quota"]=Path("/sys/fs/cgroup/cpu.max").read_text().strip()
    descriptors["load_start"]=os.getloadavg()
    descriptors["platform"]=platform.machine()
    ids={}
    for method,name in ((2,"base"),(3,"risk")):
        expected=run(a.u,v,pol,method)[1]
        ids[name]=expected
        reads=arrivals(root,v,expected,2)
        values=[]
        for j in list(range(8))+list(range(256)):
            with Stream(a.u,tuple(q[j] for q in v[:3]),v[3][j],pol,name) as stream:
                steps=[]
                for tick,(src,q,iq) in enumerate(reads[j]):
                    pick,timing=measure(stream.step,int(src),q,iq)
                    assert pick==expected[j,tick],(j,tick,pick,expected[j,tick])
                    steps.append(timing)
                values.append(steps)
        measured[name]=np.array(values[8:])
        print(name,"wall ms",np.quantile(measured[name][:,:,0],[.5,.95,.99,1.]),flush=True)
        duration,selected=timed(a.u,v,pol,method,1)
        np.testing.assert_array_equal(selected[0],expected)
        measured[name+"_native"]=duration[0]/1000.
        if name=="risk" and a.mode=="concurrent":
            dst=a.u/"private/replay_input.npz"
            if not dst.exists():np.savez_compressed(dst,rx=samples[0]["rx"],ref=v[3][0],arrivals=reads[0])
    cold=[];current=[]
    for i in list(range(4))+list(range(0,256,2)):
        _,ms=measure(old.predict,a.x,a.d,a.b,samples[i],*prior)
        cold.append(ms)
        pick,dt=measure(initialize,a.x,a.d,a.b,a.u,samples[i],model,pol)
        assert pick==ids["risk"][i,0],(i,pick,ids["risk"][i,0])
        current.append(dt)
    measured.update(full_p30=np.asarray(cold[4:]),init_p31=np.asarray(current[4:]))
    end=counters()
    descriptors["load_end"]=os.getloadavg()
    descriptors["cgroup"]={k:end[k]-v for k,v in start.items() if k in end}
    path=a.u/"export"/f"p31_{a.mode}.npz"
    assert not path.exists()
    np.savez_compressed(path,**measured)
    store_json(path.with_suffix(".json"),dict(sha=digest(path),code=CODE,phase=a.mode,hardware=False,
              seed=5101,root=31122101,shard=0,env=descriptors,weights=digest(a.u/"private/policy.json")))
    print("PASS cold-history and stateful timing",a.mode)


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    for k in ("x","d","b","c","t","u"):cli.add_argument(k,type=Path)
    cli.add_argument("--mode",choices=("concurrent","after"),required=True)
    bench(cli.parse_args())
