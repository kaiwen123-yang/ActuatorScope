"""Deadline audit on a replay clock. Real arrival spacing, simulated measured values, no bus access."""
from pathlib import Path
import argparse,csv,time,json
import numpy as np
import p19_reference as ref
import p19_bench as sim
from p19_bench import digest,store_json
from p31_latency import configure,read,inputs,policy,Stream,where,DU,counters,CODE

SIGN={**CODE,Path(__file__).name:digest(Path(__file__))}


def trace(folder):
    out=[]
    for group in ("band","turn"):
        f=folder/group/"events.csv"
        assert digest(f)==json.loads((Path(__file__).parents[1]/"results/p29_ak.json").read_text())["derived"][group]
        with f.open(encoding="utf8") as stream:
            rows=[r for r in csv.DictReader(stream) if r["phase"]=="response" and r["kind"]!="align"]
        for k,j in sorted({(r["kind"],r["repetition"]) for r in rows}):
            ns=np.array([int(r["mono_ns"]) for r in rows if r["kind"]==k and r["repetition"]==j])
            assert (np.diff(ns)>0).all()
            out.append((k,j,ns))
    assert len(out)==9
    return out


def generate(t,u,b):
    root=where(t,u,"nominal")
    v=inputs(read(u,"nominal",32),0)
    pol=policy(u,5101)
    records=trace(b/"ak")
    tasks=[]
    for n in range(72):
        name,index,ns=records[n%9]
        start=(n*31)%(len(ns)-20)
        arrival=(ns[start:start+16]-ns[start])*1.e-6+(n*7%20+1)
        src=[];packets=[];expected=[];flags=[]
        est=tuple(q[n] for q in v[:3]);target=v[3][n]
        plant=v[4][n:n+1];received=[]
        with Stream(u,est,target,pol,"risk") as run:
            for step in range(12):
                pos=step*17;stop=min(200,pos+17)
                # Treat arrival of a new sample as evidence once. Its fictitious
                # source is two milliseconds earlier. This is not a measured source time.
                avail=arrival[arrival<=pos]
                j=max(-1,int(np.floor(avail[-1]-2))) if len(avail) else -1
                assert j<pos
                a,iq=received[j] if j>=0 else (0.,0.)
                pick=run.step(j,a,iq)
                src.append(j);packets.append((a,iq));expected.append(pick);flags.append(run.values[2])
                command=np.full((1,1,stop-pos),target[pos]+DU[pick])
                out,end,_=sim.rollout(ref.build(root/"fresh",True),plant,v[5][n:n+1],v[6][n:n+1],
                       v[7][n:n+1,pos:stop],command,np.zeros((1,1)),64)
                plant=end[:,0]
                for row in out[0,0]:
                    received.append((np.rint(row[0]/.0002908882086657216)*.0002908882086657216,
                                     np.rint(row[2]*100.)*.01))
        assert np.all((np.diff(np.array([-1]+src))>0)==np.asarray(flags))
        tasks.append((est,target,pol,src,packets,expected,flags))
    return tasks


def measure(u,tasks):
    values=[];fresh=[];ids=[]
    for est,target,nets,src,obs,expected,flags in tasks:
        with Stream(u,est,target,nets,"risk") as stream:
            start=time.perf_counter_ns()
            log=[];picks=[]
            for j in range(12):
                release=start+17000000*j
                remaining=release-time.perf_counter_ns()
                if remaining>0:time.sleep(remaining*1.e-9)
                ready=time.perf_counter_ns()
                pick=stream.step(src[j],*obs[j])
                elapsed=time.perf_counter_ns()
                log.append([(ready-release)*1.e-6,(elapsed-ready)*1.e-6,(elapsed-release)*1.e-6])
                assert pick==expected[j] and stream.values[2]==flags[j]
                picks.append(pick)
            values.append(log);fresh.append(flags);ids.append(picks)
    return np.array(values),np.asarray(fresh,dtype="u1"),np.array(ids,dtype="u1")


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("b",type=Path);p.add_argument("t",type=Path);p.add_argument("u",type=Path)
    p.add_argument("--phase",choices=("busy","post"),required=True)
    a=p.parse_args();configure(5101)
    tasks=generate(a.t,a.u,a.b)
    print("PASS arrival indices and observation freshness",flush=True)
    before=counters()
    v,f,j=measure(a.u,tasks);after=counters()
    path=a.u/"export"/f"p31_{a.phase}.npz"
    assert not path.exists()
    np.savez_compressed(path,timing=v,fresh=f,picks=j)
    store_json(path.with_suffix(".json"),dict(sha=digest(path),code=SIGN,hardware=False,phase=a.phase,
              samples=len(tasks),cgroup={k:after[k]-before[k] for k in after if k in before}))
    print("PASS 72 paced traces",np.quantile(v[:,:,2],[.5,.95,.99,1]),(v[:,:,2]>17.).sum())
