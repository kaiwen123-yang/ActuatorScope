"""Fresh, paired evaluation of frozen E9. Common iteration budget and a held-value stress test."""
from common import *
import torch as t
import faults as f, plantdata as pd, observer as ob, mechanics as m, coupled as c, reliability as g
from concurrent.futures import ProcessPoolExecutor
from itertools import product
import sys

ROOT=RUN/"er/e10"
ROOT.mkdir(exist_ok=True,parents=True)
PAIRS={"nominal":366401,"load":366402}
TAGS=(*f.TAGS,"stale")
MODES=(*g.MODES,"cauchy")
N=4096

def stamp():
    return np.array([sha(Path(__file__)),*g.signature()])

def generate(task):
    tag,j=task
    dst=ROOT/f"{tag}_{j:03d}.npz"
    signature=np.array([sha(Path(__file__)),*f.code()])
    if dst.exists():
        check(np.array_equal(np.load(dst)["sig"],signature),"stale challenge")
        return
    pd.SPLITS[tag]=(PAIRS[tag],N)
    p,latent,hist,plan,ext=pd.inputs(tag,j)
    signal,y,_=pd.reference(p,latent,hist,plan,ext)
    obs=np.rint(signal/[.0005,.01])*[.0005,.01]
    base,J=f.history(p,hist)
    records={}
    for a,mode in enumerate(TAGS):
        rng=np.random.default_rng([366466,PAIRS[tag],j,a])
        if mode=="stale":
            start=rng.integers(1,pd.H-2,len(obs))
            channel=rng.integers(0,2,len(obs))
            r=np.arange(len(obs))
            x=obs.copy()
            for k in range(3):x[r,start+k,channel]=obs[r,start-1,channel]
        else:x=f.corrupt(obs,rng,mode)
        records[mode]=x
    save(dst,p=p,latent=latent,hist=hist,plan=plan,y=y,base=base,J=J,sig=signature,**records)

def load(tag):
    d={}
    for j in range(N//pd.BLOCK):
        with np.load(ROOT/f"{tag}_{j:03d}.npz") as a:
            check(np.array_equal(a["sig"],[sha(Path(__file__)),*f.code()]),"input")
            for k in a.files:
                if k!="sig":d.setdefault(k,[]).append(a[k])
    return {k:t.tensor(np.concatenate(v),device="cuda",dtype=t.float64) for k,v in d.items()}

def systems(p,hist,d):
    # Five local probes per iteration, constant commands within every 10 ms interval.
    x=d[:,None]+p.new_tensor(ob.PERTURB)
    A,b,s=m.transition(p.repeat_interleave(5,0),x.flatten(0,1))
    for _ in range(2):
        b=b+t.bmm(A,b.unsqueeze(-1)).squeeze(-1)
        A=t.bmm(A,A)
    z=m.scan(A,b,hist.repeat_interleave(5,0)/s[5])*s[:5]
    y=z[:,:,[0,4]].view(len(p),5,pd.H,2)
    J=(y[:,[1,3]]-y[:,[2,4]])/(2*ob.EPS)
    return y[:,0],(J/p.new_tensor([.001,.025])).permute(0,2,3,1)

def iterate(p,hist,obs,x,w):
    bound=p.new_tensor(ob.BOUND)
    for _ in range(2):
        pred,J=systems(p,hist,x)
        e=(obs-pred)/p.new_tensor([.001,.025])
        weight=w/(1+(e/1.5).square())
        x=(x+g.solve(J,e,weight)).clamp(-bound,bound)
    return x

def load_net(mode,s,sig):
    path=g.ROOT/f"{mode}_{s}.pt"
    r=json.loads(path.with_suffix(".json").read_text())
    check(r["sig"]["code"]==sig and r["weight"]==sha(path),"weight")
    ck=t.load(path,weights_only=True,map_location="cuda")
    check(ck["sig"]==r["sig"] and r["sig"]["seed"]==s and r["sig"]["mode"]==mode,"model")
    model=g.PortGate(mode).cuda()
    model.load_state_dict(ck["model"])
    return model.eval(),ck["scale"]

@t.inference_mode()
def run(tag):
    verify();c.setup(3601)
    code=stamp()
    models={(v,s):load_net(v,s,code[1:].tolist()) for v,s in product(g.MODES,SEEDS)}
    a=load(tag)
    p,hist,J=a["p"],a["hist"],a["J"]
    base,jac=systems(p[:32],hist[:32],t.zeros_like(a["latent"][:32]))
    t.testing.assert_close(base,a["base"][:32],atol=1.e-8,rtol=1.e-8)
    t.testing.assert_close(jac,J[:32],atol=1.e-7,rtol=1.e-7)
    true=m.outcome(a["y"],a["plan"][:,0])
    for mode in TAGS:
        dest=ROOT/f"rows_{tag}_{mode}.npz"
        if dest.exists():
            check(np.array_equal(np.load(dest)["sig"],code),"old run")
            continue
        obs=a[mode]
        token,e,_=g.feature(p,hist,obs,a["base"],J)
        out={}
        for v in MODES:
            tmp={1:[],3:[]}
            for s in SEEDS:
                if v=="cauchy":
                    w=t.ones_like(e)
                    bound=p.new_tensor(ob.BOUND)
                    delta=g.solve(J,e,1/(1+(e/1.5)**2)).clamp(-bound,bound)
                else:
                    net,(mu,sd)=models[v,s]
                    x=((token.float()-mu)/sd).clamp(-10,10)
                    par,weights=zip(*[net(u,j,r,True) for u,j,r in zip(x.split(512),J.float().split(512),e.float().split(512))])
                    delta=t.cat(par).double()
                    w=t.cat(weights).double()
                    if v in ("ordinary","random"):w=t.ones_like(w)
                    if v=="reverse":w=w.flip(1)
                refined=iterate(p,hist,obs,delta,w)
                if v=="cauchy":
                    from nonlinear import identify
                    control=identify(p[:8].cpu().numpy(),hist[:8].cpu().numpy(),obs[:8].cpu().numpy(),True)
                    np.testing.assert_allclose(refined[:8].cpu().numpy(),control,atol=1.e-7,rtol=1.e-7)
                for count,params in ((1,delta),(3,refined)):
                    z,_=m.branch(p,params,hist,a["plan"])
                    pred=m.outcome(z,a["plan"][:,0])
                    rows=m.evaluate(z,a["y"],pred,true,params,a["latent"])
                    check(t.isfinite(rows).all().item(),"finite scoring")
                    tmp[count].append(rows.cpu().numpy())
                if v=="cauchy":
                    for count in tmp:tmp[count]*=3
                    break
            for count in tmp:out[v+str(count)]=np.stack(tmp[count])
        save(dest,**out,sig=code)
        print("complete",tag,mode,flush=True)

def score():
    code=stamp()
    results={}
    for tag,mode in product(PAIRS,TAGS):
        with np.load(ROOT/f"rows_{tag}_{mode}.npz") as f0:
            check(np.array_equal(f0["sig"],code),"signature")
            data={k:f0[k] for k in f0.files if k!="sig"}
        check(len(data)==14 and all(v.shape==(3,N,13) for v in data.values()),"table")
        pairs={}
        for n in ("1","3"):
            a=data["weighted"+n]
            for k in MODES:
                if k!="weighted":pairs[k+n]=c.compare(a,data[k+n])
        pairs["more_iterations"]=c.compare(data["weighted3"],data["weighted1"])
        results[tag+"_"+mode]=dict(table={k:m.summarize(v) for k,v in data.items()},pairs=pairs)
    report("e10",seeds=PAIRS,parents=N,columns=m.COLUMNS,results=results)

if __name__=="__main__":
    verify()
    if sys.argv[1]=="make":
        with ProcessPoolExecutor(int(os.getenv("AS_WORKERS",14))) as pool:
            for j,_ in enumerate(pool.map(generate,product(PAIRS,range(N//pd.BLOCK)))):
                if (j+1)%16==0:print("CPU",j+1,flush=True)
    elif sys.argv[1]=="score":score()
    else:run(sys.argv[1])
