"""E16. Unknown-sign exogenous pulses: fixed choices made strictly before the disturbance."""
from common import *
import mechanics as m, fresh as f, faults, coupled as c, retest, plantdata as pd, reliability as g
import torch as t
import sys
from concurrent.futures import ProcessPoolExecutor
from itertools import product

ROOT=RUN/"er/pulse16"
ROOT.mkdir(exist_ok=True,parents=True)
N=4096
SEED=366601
OBS=("clean","burst")
SCENARIOS=("none","expected","late")
ACTIONS=("ignore","average","worst")
MODELS=("plain1","keep1","plain3","release3","rand3","fixed3")
def sig():
    return np.array([sha(Path(__file__)),*retest.digest()])

def pulse(case):
    x=np.zeros(pd.FUTURE)
    if case=="expected":x[3:11]=.19
    elif case=="late":x[7:14]=.10
    else:check(case=="none","case")
    return x

def block(j):
    dst=ROOT/f"{j:03d}.npz"
    version=np.array([sha(Path(__file__)),*faults.code()])
    if dst.exists():
        check(np.array_equal(np.load(dst)["sig"],version),"shard")
        return
    pd.SPLITS["load"]=(SEED,N)
    p,d,hist,plan,_=pd.inputs("load",j)
    rows={};prefix=None
    for case in SCENARIOS:
        a=[]
        for sign in (-1,1):
            u=np.broadcast_to(pulse(case)*sign,(len(p),pd.FUTURE))
            y,z,state=pd.reference(p,d,hist,plan,u)
            if prefix is None:prefix=y,state
            np.testing.assert_array_equal(prefix[0],y)
            np.testing.assert_array_equal(prefix[1],state)
            a.append(z)
        rows["y_"+case]=np.stack(a,1)
    np.testing.assert_array_equal(rows["y_none"][:,0],rows["y_none"][:,1])
    obs=np.rint(prefix[0]/[.0005,.01])*[.0005,.01]
    base,J=faults.history(p,hist)
    burst=faults.corrupt(obs,np.random.default_rng([SEED,90,j]),"burst")
    save(dst,p=p,hist=hist,plan=plan,base=base,J=J,latent=d,clean=obs,burst=burst,sig=version,**rows)

def load():
    values={}
    for j in range(N//pd.BLOCK):
        with np.load(ROOT/f"{j:03d}.npz") as a:
            check(np.array_equal(a["sig"],[sha(Path(__file__)),*faults.code()]),"generation")
            for k in a.files:
                if k!="sig":values.setdefault(k,[]).append(a[k])
    return {k:t.tensor(np.concatenate(v),dtype=t.float64,device="cuda") for k,v in values.items()}

def response(p,d,case):
    # Exact held torque input for the linear E3 generator. b_ext = (I-A) x_equilibrium per unit torque.
    A,_,s=m.transition(p,d)
    a=1/(p[:,7]*(1+d[:,0]))
    z=t.zeros_like(a)
    eq=t.stack([a,z,a+1/p[:,2],z,-1/p[:,6]],1)/s[:5]
    b=eq-(A@eq[:,:,None]).squeeze(2)
    seq=p.new_tensor(pulse(case)).repeat_interleave(pd.SAMPLES)[None,:].expand(len(p),-1)
    u=m.scan(A,b,seq)*s[:5]
    torque=p[:,2,None]*(u[:,:,0]-u[:,:,2])+(p[:,3]*(1+d[:,1]))[:,None]*(u[:,:,1]-u[:,:,3])
    return t.stack([u[:,:,2],u[:,:,4],torque],2)

def scenario_cost(z,plan):
    return m.price(m.outcome(z.flatten(1,2),plan[:,0])).view(len(z),2,3)

def choose(p,hist,plan,delta):
    # Only the declared forecast distribution enters this function.
    base=m.branch(p,delta,hist,plan)[0]
    change=response(p,delta,"expected")[:,None]
    pm=scenario_cost(t.stack([base-change,base+change],1),plan)
    return t.stack([m.price(m.outcome(base,plan[:,0])).argmin(-1),
                    pm.mean(1).argmin(-1),pm.amax(1).argmin(-1)],1)

def measure(truth,shaft,actions):
    # Same action in both sign branches, selected before either target is read.
    mean=truth.mean(1)
    worst=truth.amax(1)
    informed=truth.amin(2).mean(1)
    common=mean.amin(1)
    chosen=mean.gather(1,actions)
    regret=chosen-common[:,None]
    perfect=chosen-informed[:,None]
    penalty=worst.gather(1,actions)-worst.amin(1)[:,None]
    load=shaft.gather(1,actions)
    check((regret>=-1e-10).all() and (penalty>=-1e-10).all(),"order")
    t.testing.assert_close(perfect-regret,(common-informed)[:,None].expand_as(regret))
    return t.stack([regret,perfect,penalty,load,(actions!=actions[:,:1]).double()],2)

@t.inference_mode()
def run(obs):
    c.setup(3601);version=sig()
    a=load()
    # Diagnostic only. This block uses hidden coefficients and never sets the selector.
    base=m.branch(a["p"],a["latent"],a["hist"],a["plan"])[0]
    gap=0.
    for case in SCENARIOS:
        delta=response(a["p"],a["latent"],case)[:,None]
        z=t.stack([base-delta,base+delta],1)
        gap=max(gap,float((z-a["y_"+case]).abs().max()))
    check(gap<1.e-8,"SciPy pulse reconstruction")
    public={k:a[k] for k in ("p","hist","base","J",obs)}
    chosen={}
    for s in SEEDS:
        nets={k:f.load_net(k,s,g.signature()) for k in ("ordinary","weighted","weighted_random")}
        coeff=retest.infer_all(public,obs,nets)
        for name in MODELS:
            x=choose(a["p"],a["hist"],a["plan"],coeff[name])
            chosen.setdefault(name,[]).append(x)
        print(obs,s,"verified",gap,flush=True)
    results={}
    for case in SCENARIOS:
        truth=scenario_cost(a["y_"+case],a["plan"])
        shaft=a["y_"+case][...,2].abs().amax(3).amax(1)
        results[case+"_support"]=np.array([float((truth.mean(1).amin(1)-truth.amin(2).mean(1)).mean()),
                int((truth[:,0].argmin(1)!=truth[:,1].argmin(1)).sum())])
        for name,choices in chosen.items():
            results[case+"_"+name]=np.stack([measure(truth,shaft,h).cpu().numpy() for h in choices])
    save(ROOT/f"actions_{obs}.npz",sig=version,gap=np.array(gap),**results)

def summarize(job):
    obs,case=job
    with np.load(ROOT/f"actions_{obs}.npz") as a:
        check(np.array_equal(a["sig"],sig()),"version")
        models={k:a[case+"_"+k] for k in MODELS}
        supp=a[case+"_support"].tolist()
        gap=float(a["gap"])
    check(all(v.shape==(3,N,3,5) and np.isfinite(v).all() for v in models.values()),"matrix")
    table={}
    for name,v in models.items():
        for j,policy in enumerate(ACTIONS):table[name+"_"+policy]=m.summarize(v[:,:,j])
    pairs={}
    for name in ("plain3","release3","fixed3","keep1"):
        x=models[name]
        for j in (1,2):pairs[name+"_"+ACTIONS[j]+"_over_ignore"]=c.compare(x[:,:,j],x[:,:,0])
    for ctrl in ("plain3","fixed3","rand3"):
        pairs["release3_over_"+ctrl]=c.compare(models["release3"][:,:,1],models[ctrl][:,:,1])
    return obs+"_"+case,dict(table=table,pairs=pairs,oracle_gap=supp[0],different_optima=int(supp[1]),max_verify_gap=gap)
if __name__=="__main__":
    verify()
    if sys.argv[1]=="make":
        with ProcessPoolExecutor(int(os.getenv("AS_WORKERS",14))) as pool:
            for j,_ in enumerate(pool.map(block,range(N//pd.BLOCK))):
                if (j+1)%8==0:print("CPU",j+1,flush=True)
    elif sys.argv[1]=="score":
        with ProcessPoolExecutor(6) as pool:rows=dict(pool.map(summarize,product(OBS,SCENARIOS)))
        report("e16",seed=SEED,parents=N,results=rows,columns=["mean_regret","clairvoyant_regret","worst_regret","worst_shaft_Nm","action_change"])
    else:run(sys.argv[1])
