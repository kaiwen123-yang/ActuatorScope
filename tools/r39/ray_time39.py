"""Paired CPU cost of the four searches on exactly the same single-device states."""
from base39 import *
from service39 import tickms,NAMES,s,subgroup,prime,blocks,replay,HELD,SEED
import device39 as cpu
import rays39 as alg
from rays39 import t,core,search
from online39 import permission
from ray_data39 import BASE

OUTPUT=BASE/"profiling"
OUTPUT.mkdir(exist_ok=True)


@t.inference_mode()
def decide(dev,x,scheme):
    ref=cpu.tensor(x[None])
    active=t.zeros_like(ref)
    p,z,h=dev.state
    center=(z*p[...,None]).sum(1,keepdim=True)
    world=t.cat([center,z],1)
    first=search.basis(len(x),1,active)
    options=search.first(active,first,1)
    left=cpu.run(world,dev.last,options,dev.measured,ref)
    before=tickms()
    extra=alg.second(scheme,left,t.ones_like(p[:,:1]),p,ref,active,first)
    cost=tickms()-before
    right=cpu.run(world,dev.last,extra,dev.measured,ref)
    paths=t.cat((left,right),1)
    plans=t.cat((options,extra),1)
    delta,logits,_=dev.model.assess(dev.state,paths,ref,plans)
    valid=permission(delta.numpy(),logits[...,0].sigmoid().numpy(),"strict15")
    idx=int(np.where(valid,delta.numpy()[...,0],-np.inf).argmax())
    return plans[0,idx].numpy().copy(),idx,cost


def main():
    cpu.setup()
    model=core.fetch("joint",SEED,"cpu")
    rng=np.random.default_rng(3908270)
    records=[]
    for t0 in NAMES:
        for k in s.u.KINDS:
            v,h=subgroup(t0,k,0,HELD)
            baseline,_=replay.baseline(k,v,h)
            packets=s.u.basic.ref.receive(baseline[...,1:4],h["noise"])
            for i in range(len(baseline)):
                current={key:b[i:i+1]for key,b in v.items()}
                ref=current["ref"][0]
                dev=prime(model,current)
                for tick in (0,4,8,12):
                    a=tickms()
                    dev.update(*blocks(current,baseline[i],packets[i],tick))
                    update=tickms()-a
                    if not records:
                        for scheme in alg.SEARCH:
                            decide(dev,ref[tick:],scheme)
                    old=dev.choose(ref[tick:],np.zeros(20-tick,"f"),"strict15",False)
                    for idx in rng.permutation(4):
                        scheme=alg.SEARCH[idx]
                        ts=tickms()
                        act,choice,extra=decide(dev,ref[tick:],scheme)
                        elapsed=tickms()-ts
                        if scheme=="mean_dir":
                            assert choice==old["choice"]
                            np.testing.assert_array_equal(act,old["action"])
                        records.append(dict(tag=t0,kind=k,row=i,tick=tick,scheme=scheme,choice=choice,
                           total_ms=update+elapsed,update_ms=update,plan_ms=elapsed,direction_ms=extra))
            print(t0,k,len(records),flush=True)
    assert len(records)==4096
    table=[]
    for scheme in alg.SEARCH:
        for tick in (-1,0,4,8,12):
            chosen=[r for r in records if r["scheme"]==scheme and (tick<0 or r["tick"]==tick)]
            col=lambda c:np.array([a[c]for a in chosen])
            total=col("total_ms")
            table.append(dict(search=scheme,tick=tick,requests=len(chosen),late=int((total>20.).sum()),
                p50_ms=np.median(total),p95_ms=np.quantile(total,.95),p99_ms=np.quantile(total,.99),max_ms=total.max(),
                direction_p50_ms=np.median(col("direction_ms")),direction_p95_ms=np.quantile(col("direction_ms"),.95),
                plan_p95_ms=np.quantile(col("plan_ms"),.95)))
    export(OUTPUT/"raw.csv",records)
    export(OUTPUT/"ray_timing.csv",table)
    write(OUTPUT/"ray_clock.json",dict(raw=sha(OUTPUT/"raw.csv"),summary=sha(OUTPUT/"ray_timing.csv"),
            inputs=sha(cpu.ROOT/"groups.json"),model=sha(core.files("joint",SEED)[0]),
            code=signed(__file__,cpu.__file__,alg.__file__)))
    print("timed",len(records))


if __name__=="__main__":
    main()
