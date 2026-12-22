"""E17. Compare one-shot corrective actions at a fixed deadline using the same optional post-cut measurements."""
from common import *
import torch as t
from itertools import product
from concurrent.futures import ProcessPoolExecutor
import latedata as d, pulses as u, retest, coupled as c, mechanics as m, fresh as f, reliability as g, plantdata as pd
import sys

METHODS=("plain3","release3","fixed3","keep1")
POLICIES=("blind","ongoing","unload")
def signature():return np.array([sha(Path(__file__)),sha(Path(d.__file__)),*u.sig()])

def load():
    rows={}
    code=signature()
    for j in range(d.N//pd.BLOCK):
        with np.load(d.ROOT/f"{j:03d}.npz") as a:
            check(np.array_equal(a["sig"],code[1:]),"generation")
            for k in a.files:
                if k!="sig":rows.setdefault(k,[]).append(a[k])
    return {k:t.tensor(np.concatenate(v),device="cuda",dtype=t.float64) for k,v in rows.items()}

def paths(p,x,hist,plan):
    # Nominal prediction and response to a unit persistent external torque, using only the estimated plant.
    z,cut=m.branch(p,x,hist,plan)
    A,b,scale=m.transition(p,x)
    base=m.scan(A,b,plan[:,0].repeat_interleave(pd.SAMPLES,1)/scale[5],cut/scale[:5])*scale[:5]
    q=1/(p[:,7]*(1+x[:,0]))
    zero=t.zeros_like(q)
    eq=t.stack([q,zero,q+1/p[:,2],zero,-1/p[:,6]],1)/scale[:5]
    input_column=eq-(A@eq[:,:,None]).squeeze(-1)
    step=m.scan(A,input_column,p.new_ones((len(p),80)))*scale[:5]
    tau=p[:,2,None]*(step[:,:,0]-step[:,:,2])+(p[:,3]*(1+x[:,1]))[:,None]*(step[:,:,1]-step[:,:,3])
    impulse=t.stack([step[...,0],step[...,4],step[...,2],tau],2)
    return z,base[:,3::4][:,:,[0,4]],t.cat([impulse.new_zeros((len(p),1,4)),impulse],1)

def hypotheses(ticks,unload,device):
    # First option zero torque. Others start on the 10 ms grid, last 80 ms unless release already observed.
    pairs=[(0,0)]+[(j,j+8) for j in range(ticks)]
    if unload:pairs.extend([(j,k) for j in range(ticks) for k in range(j+1,ticks)])
    starts,ends=t.tensor(pairs,dtype=t.long,device=device).T
    penalty=t.where(ends==0,0.,t.where(ends<ticks,18.,9.))
    return starts,ends,penalty

def pick(z,base,step,plan,feedback,case):
    n=len(z)
    ticks=feedback.shape[2]
    if case=="blind":
        k=m.price(m.outcome(z,plan[:,0])).argmin(1)
        return k[:,None].expand(-1,2),z.new_zeros((n,2))
    starts,ends,penalty=hypotheses(ticks,case=="unload",z.device)
    sample=4*t.arange(1,ticks+1,device=z.device)
    scale=base.new_tensor([.001,.025])
    obs=((feedback-base[:,None,:ticks])/scale).flatten(2)
    a=(sample[None]-4*starts[:,None]).clamp_min(0)
    b=(sample[None]-4*ends[:,None]).clamp_min(0)
    X=((step[:,a,:2]-step[:,b,:2])/scale).flatten(2)
    cross=t.bmm(obs,X.transpose(1,2))
    energy=X.square().sum(-1)[:,None]+1.e-9
    estimate=(cross/energy).clamp(-.25,.25)
    reduction=2*cross*estimate-energy*estimate.square()-penalty
    chosen=reduction.argmax(2)
    amplitude=estimate.gather(2,chosen[:,:,None]).squeeze(-1)
    ts=t.arange(1,81,device=z.device)
    def shifted(index):
        times=(ts-4*index[chosen][:,:,None]).clamp_min(0)
        return step[t.arange(n,device=z.device)[:,None,None],times]
    change=(shifted(starts)-shifted(ends))*amplitude[:,:,None,None]
    costs=u.scenario_cost(z[:,None]+change[:,:,:, [2,1,3]][:,:,None],plan)
    return costs.argmin(-1),amplitude

def measure(cost,shaft,action,blind,amp):
    best=cost.amin(2)
    ix=action[:,:,None]
    regret=cost.gather(2,ix).squeeze(-1)-best
    burden=shaft.gather(2,ix).squeeze(-1)
    return t.stack([regret,burden,(action!=blind).double(),(amp!=0).double(),
                    (action!=cost.argmin(-1)).double()],2).mean(1).cpu().numpy()

@t.inference_mode()
def run(time):
    check(time in d.TIMES,"deadline")
    c.setup(3601)
    ver=signature();a=load()
    out={}
    for s in SEEDS:
        nets={v:f.load_net(v,s,g.signature()) for v in ("ordinary","weighted","weighted_random")}
        temp={}
        for off in range(0,d.N,1024):
            data={k:v[off:off+1024] for k,v in a.items()}
            est=retest.infer_all({k:data[k] for k in ("p","hist","clean","base","J")},"clean",nets)
            plan=data[f"plan{time}"]
            for model in METHODS:
                z,base,step=paths(data["p"],est[model],data["hist"],plan)
                for policy in POLICIES:
                    decisions={}
                    for scenario in d.CASES:
                        obs=data[f"obs{time}_{scenario}"]
                        action,amp=pick(z,base,step,plan,obs,policy)
                        decisions[scenario]=action
                        if policy=="blind":blind=action
                        if policy=="blind" or scenario=="none":check(t.equal(action[:,0],action[:,1]),"sign leak")
                        value=measure(data[f"price{time}_{scenario}"],data[f"shaft{time}_{scenario}"],action,blind,amp)
                        temp.setdefault(f"{scenario}_{model}_{policy}",[]).append(value)
                    if time==4:
                        check(t.equal(decisions["expected"],decisions["short"]),"future release")
                        check(t.equal(decisions["none"],decisions["late"]),"future onset")
        for k,v in temp.items():out.setdefault(k,[]).append(np.concatenate(v))
        print("verified",time,s,flush=True)
    save(d.ROOT/f"choices{time}.npz",**{k:np.stack(v) for k,v in out.items()},sig=ver)

def grouped(job):
    time,case=job
    with np.load(d.ROOT/f"choices{time}.npz") as a:
        check(np.array_equal(a["sig"],signature()),"signatures")
        data={tag+"_"+pol:a[f"{case}_{tag}_{pol}"] for tag,pol in product(METHODS,POLICIES)}
    check(all(v.shape==(3,d.N,5) and np.isfinite(v).all() for v in data.values()),"group")
    pairs={tag+"_feedback":c.compare(data[tag+"_unload"],data[tag+"_blind"]) for tag in METHODS}
    pairs["unload_over_ongoing"]=c.compare(data["release3_unload"],data["release3_ongoing"])
    for model in ("plain3","fixed3","keep1"):
        pairs["B_over_"+model]=c.compare(data["release3_unload"],data[model+"_unload"])
    return f"{time*10}_{case}",dict(table={k:m.summarize(v) for k,v in data.items()},pairs=pairs)

if __name__=="__main__":
    verify()
    if sys.argv[1]=="score":
        with ProcessPoolExecutor(8) as pool:results=dict(pool.map(grouped,product(d.TIMES,d.CASES)))
        report("e17",seed=d.SEED,parents=d.N,results=results,columns=["regret","shaft_Nm","changed","detected","wrong"])
    else:run(int(sys.argv[1]))
