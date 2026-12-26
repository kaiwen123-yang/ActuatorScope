"""CPU diagnosis: remove only work that is masked by the signals model, and compare two trained paths."""
from pathlib import Path
import time,sys
import torch as t
import numpy as np
from core38 import D,SEEDS,SRC,sha,signed,read,write,load,save
from latent_cpu_check38 import version
from latent_online38 import run_one,CASES,COUNT,THREADS,metrics
from latent_cpu38 import construct,weights,Online,SCALE
from latent_swap38 import R
import latent_observer38 as ob
from firmware_control38 import rows
from firmware38 import advance,begin,assignment,X
from closed38 import costs,export

OUT=X/"light"
OUT.mkdir(exist_ok=True)
METHODS=("belief","signals")


class Messages(Online):
    def __init__(self,model,v,row):
        assert model.method=="signals" and model.mask[30:].count_nonzero()==0
        self.net=model
        self.c=np.concatenate([2*v["fit_normalized"][row]-1,np.log1p(v["fit_residual"][row]),
                np.log1p(v["fit_score"][row:row+1])]).astype("f")
        self.prev=np.array([v["cmd"][row,47]],"f")
        self.packet=np.array(v["packet"][row,47],"f")
        self.threads=THREADS
        self.hidden=None
        self.state=None

    def read_one(self,cmd,y):
        u=np.array([self.prev[0],cmd],"f")/.08
        b,a=np.array([self.packet,y],"f")/SCALE[:3]
        x=np.zeros(128,"f")
        x[:12]=np.concatenate((u[1:],a,np.diff(u),a-b,np.array([u[1]-a[0],u[0]-a[0],
                 (a[0]-b[0]-np.float32(.375)*(a[1]+b[1]))*np.float32(15.),
                 (a[2]-b[2])*np.float32(3.)],"f")))
        x[12:30]=self.c
        self.prev[0]=cmd
        self.packet=np.array(y,"f",copy=True)
        return x.clip(-20.,20.).astype("float16")


def light(model,v,row):
    o=Messages(model,v,row)
    x=o.warm(v["cmd"][row,48:159],v["packet"][row,48:159])
    return o,x


def observe(models,m,seed,v,row):
    return light(models[m][seed],v,row) if m=="signals" else construct(models[m][seed],v,row,THREADS)


def sign():
    return dict(cpu=version(),source=signed(__file__,SRC/"latent_online38.py"),batch=sha(R/"done.json"),
           weights={str(s):sha(D/"latent/models"/f"signals_{s}.pt")for s in SEEDS})


@t.inference_mode()
def pilot(models,heads):
    from core38 import checked
    import planner38 as p
    peaks=[]
    for tag in ("pilot_shift","pilot"):
        v=p.visible(tag,8)
        h={k:x[:8] for k,x in checked(tag,"teacher",("x","z","noise","past")).items()}
        for row in range(8):
            model=models["signals"][6101]
            old,x=construct(model,v,row,THREADS)
            fast,y=light(model,v,row)
            np.testing.assert_array_equal(x[:,:30],y[:,:30])
            for a,b in zip(old.state,fast.state):
                t.testing.assert_close(a,b,atol=0.,rtol=0.)
            u=run_one("base",row,v,h,old,1,heads,False)
            v0=run_one("base",row,v,h,fast,1,heads,False)
            for k in ("plans","trace"):
                np.testing.assert_array_equal(u[k],v0[k])
            np.testing.assert_array_equal(u["times"][:,4],v0["times"][:,4])
            peaks.append(float(abs(u["trace"]-v0["trace"]).max()))
    write(OUT/"pilot.json",dict(signature=sign(),trials=len(peaks),max_gap=max(peaks)))
    print(len(peaks),max(peaks),flush=True)


def run(models,heads):
    version=sign()
    assert read(OUT/"pilot.json")["signature"]==version
    for j,(tag,kind) in enumerate(CASES):
        f=OUT/(tag+"_"+kind+".npz")
        if f.with_suffix(".json").exists():
            info=read(f.with_suffix(".json"))
            assert info["source"]==version and info["sha"]==sha(f)
            continue
        v,h=rows(tag,kind)
        rows0=[]
        order=np.random.default_rng([3803680,j]).integers(0,2,COUNT)
        start=time.monotonic()
        for i in range(COUNT*2):
            seed=int(assignment(tag)[i//2])
            trials={}
            for m in (METHODS if order[i//2]==0 else METHODS[::-1]):
                for guard in (False,True):
                    begin0=time.perf_counter()
                    live,_=observe(models,m,seed,v,i)
                    ms=(time.perf_counter()-begin0)*1000.
                    r=run_one(kind,i,v,h,live,1,heads,guard)
                    r["init"]=ms
                    trials[m,guard]=r
            rows0.append({k:np.stack([trials[m,g][k]for m in METHODS for g in (False,True)])for k in r})
            if i%32==31:
                print(tag,kind,i+1,round(time.monotonic()-start,1),flush=True)
        save(f,**{k:np.stack([r[k]for r in rows0]) for k in rows0[0]},order=order)
        write(f.with_suffix(".json"),dict(source=version,sha=sha(f)))
    report()


def report():
    main=[]
    clock=[]
    agreement=[]
    entries=[]
    ver=sign()
    for tag,kind in CASES:
        f=OUT/(tag+"_"+kind+".npz")
        meta=read(f.with_suffix(".json"))
        assert meta["source"]==ver and meta["sha"]==sha(f)
        a=load(f)
        n=COUNT*2
        v,h=rows(tag,kind)
        v={k:v0[:n] for k,v0 in v.items()}
        h={k:v0[:n] for k,v0 in h.items()}
        base=advance(kind,v,h,0,np.zeros((n,20)),begin(v,h))[0]
        actual=a["trace"]
        cost=costs(np.concatenate([base[:,None],actual],1),v["ref"][:,:20].astype("d"),h["past"])
        for j,m in enumerate(METHODS):
            key=R/f"{m}_{tag}_{kind}.npz"
            assert sha(key)==read(key.with_suffix(".json"))["sha"]
            old=load(key)
            gap=abs(old["trace"][:n,:,0]-actual[:,2*j,:,0])
            agreement.append(dict(group=tag,profile=kind,model=m,decisions=4*n,
                      option_mismatch=int((old["decision"][:n,:,0]!=a["times"][:,2*j,:,4]).sum()),
                      max_command_diff=gap.max(),episodes_above_1urad=int((gap>1.e-6).any(1).sum()),
                      belief_first=int((a["order"]==0).sum())))
            for guard in (False,True):
                idx=j*2+int(guard)
                elapsed=a["times"][:,idx]
                planned=a["plans"][:,idx]
                trace=actual[:,idx]
                reset=advance(kind,v,h,0,planned[:,-1],begin(v,h))[0]
                np.testing.assert_array_equal(reset,trace)
                skipped=elapsed[...,5].astype(bool)
                late=elapsed[...,6].astype(bool)
                np.testing.assert_array_equal((elapsed[:,:,1:4].sum(-1)>20.)&~skipped,late)
                if guard:
                    prior=np.concatenate([np.zeros_like(planned[:,:1]),planned[:,:-1]],1)
                    np.testing.assert_array_equal(planned[late|skipped],prior[late|skipped])
                    good=~(late|skipped).any(1)
                    np.testing.assert_array_equal(trace[good],actual[:,idx-1][good])
                init=a["init"][:,idx]
                row=dict(group=tag,profile=kind,model=m,timing="measured"if guard else "nominal",
                         parents=COUNT,arms=n,slots=4*n,warm_median_ms=np.median(init),
                         skipped=int(skipped.sum()),late=int(late.sum()),
                         affected_arms=int((abs(trace[:,:,0]-actual[:,2*j,:,0])>1.e-7).any(1).sum()),
                         **metrics(cost[:,idx+1],cost[:,0]))
                main.append(row)
                if guard:
                    values=elapsed[~skipped,1:4]
                    entries.append((m,values))
                    for label,c in (("update",0),("search",1),("all",None)):
                        times=values[:,c]if c is not None else values.sum(1)
                        clock.append(dict(group=tag,profile=kind,model=m,part=label,
                          n=len(times),p50=np.median(times),p95=np.percentile(times,95),
                          p99=np.percentile(times,99),max_ms=times.max()))
    for m in METHODS:
        v=np.concatenate([x for name,x in entries if name==m])
        for label,c in (("update",0),("search",1),("all",None)):
            times=v[:,c]if c is not None else v.sum(1)
            clock.append(dict(group="all",profile="combined",model=m,part=label,
                n=len(times),p50=np.median(times),p95=np.percentile(times,95),
                p99=np.percentile(times,99),max_ms=times.max()))
    assert len(main)==16 and len(agreement)==8
    out={}
    for label,arr in (("light",main),("light_latency",clock),("light_match",agreement)):
        path=OUT/(label+".csv")
        export(path,arr)
        out[path.name]=sha(path)
    write(OUT/"done.json",dict(version=ver,files=out,parents=128,runs=2048,positions=8192))
    print("verified",len(main),len(agreement),flush=True)


if __name__=="__main__":
    if sys.argv[1]=="report":
        report()
    else:
        a,heads=weights()
        models=dict(belief=a,signals={s:ob.fetch("signals",s,"cpu")for s in SEEDS})
        if sys.argv[1]=="pilot":
            pilot(models,heads)
        elif sys.argv[1]=="run":
            run(models,heads)
        else:
            raise ValueError(sys.argv[1])
