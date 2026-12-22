"""Predeclared E13 replication of E12 on new parents. No fitting or hardware."""
from common import *
import fresh as f, release as r, coupled as c, reliability as g, observer as ob, mechanics as m
import faults, plantdata as pd, torch as t, sys
from concurrent.futures import ProcessPoolExecutor
from itertools import product

ROOT=RUN/"er/retest13"
ROOT.mkdir(exist_ok=True,parents=True)
N=8192
SEEDS13={"nominal":366501,"load":366502}
METHODS=("plain1","plain3","keep1","keep3","release2","release3","rand1","rand3","fixed1","fixed3","cauchy1","cauchy3")
def digest():return np.array([sha(Path(__file__)),*r.signature().tolist()])

def shard(job):
    tag,j=job
    file=ROOT/f"{tag}_{j:03d}.npz"
    sig=np.array([sha(Path(__file__)),*faults.code()])
    if file.exists():
        check(np.array_equal(np.load(file)["sig"],sig),"stale generator")
        return
    pd.SPLITS[tag]=(SEEDS13[tag],N)
    p,d,h,plan,ext=pd.inputs(tag,j)
    clean,y,_=pd.reference(p,d,h,plan,ext)
    obs=np.rint(clean/[.0005,.01])*[.0005,.01]
    base,J=faults.history(p,h)
    cases={}
    for i,name in enumerate(f.TAGS):
        rng=np.random.default_rng([366599,SEEDS13[tag],j,i])
        if name=="stale":
            start=rng.integers(1,pd.H-2,len(obs))
            channel=rng.integers(0,2,len(obs))
            x=obs.copy()
            idx=np.arange(len(obs))
            for k in range(3):x[idx,start+k,channel]=obs[idx,start-1,channel]
        else:x=faults.corrupt(obs,rng,name)
        cases[name]=x
    save(file,sig=sig,**cases,p=p,hist=h,plan=plan,latent=d,base=base,J=J,y=y)

def read(tag):
    values={}
    for j in range(N//pd.BLOCK):
        with np.load(ROOT/f"{tag}_{j:03d}.npz") as data:
            check(np.array_equal(data["sig"],[sha(Path(__file__)),*faults.code()]),"shard")
            for k in data.files:
                if k!="sig":values.setdefault(k,[]).append(data[k])
    return {k:t.tensor(np.concatenate(v),device="cuda",dtype=t.float64) for k,v in values.items()}

def infer_all(a,mode,nets):
    args=a["p"],a["hist"],a[mode]
    token,e,d=g.feature(*args,a["base"],a["J"])
    bound=e.new_tensor(ob.BOUND)
    ones=t.ones_like(e)
    clamp=lambda x:x.clamp(-bound,bound)
    out={"fixed1":clamp(d),"cauchy1":clamp(g.solve(a["J"],e,1/(1+(e/1.5)**2)))}
    for k in ("fixed","cauchy"):
        out[k+"3"]=f.iterate(*args,out[k+"1"],ones)
    for arm,key in (("plain","ordinary"),("keep","weighted"),("rand","weighted_random")):
        x,w=r.infer(nets[key],token,a["J"],e)
        out[arm+"1"]=x
        out[arm+"3"]=f.iterate(*args,x,w if arm=="keep" else ones)
    out["release2"]=r.step(*args,out["keep1"],ones)
    out["release3"]=r.step(*args,out["release2"],ones)
    check(set(out)==set(METHODS),"missing method")
    return out

@t.inference_mode()
def run(tag):
    c.setup(3601)
    sig=digest()
    a=read(tag)
    nets={s:{k:f.load_net(k,s,sig[3:].tolist()) for k in ("ordinary","weighted","weighted_random")} for s in SEEDS}
    check(len(a["p"])==N,"parents")
    for mode in f.TAGS:
        path=ROOT/f"rows_{tag}_{mode}.npz"
        if path.exists():
            check(np.array_equal(np.load(path)["sig"],sig),"cache")
            continue
        vals={}
        for s in SEEDS:
            tmp={}
            for off in range(0,N,2048):
                batch={k:v[off:off+2048] for k,v in a.items()}
                available={k:batch[k] for k in ("p","hist","base","J",mode)}
                estimates=infer_all(available,mode,nets[s])
                # Access intervention truth only after the cut estimates are frozen.
                true=m.outcome(batch["y"],batch["plan"][:,0])
                for name,x in estimates.items():
                    if (name.startswith("cauchy") or name.startswith("fixed")) and s!=SEEDS[0]:continue
                    tmp.setdefault(name,[]).append(r.metric(batch,x,true))
            for name,v in tmp.items():vals.setdefault(name,[]).append(np.concatenate(v))
        results={k:np.stack(v if len(v)>1 else v*3) for k,v in vals.items()}
        check(set(results)==set(METHODS) and all(v.shape==(3,N,13) and np.isfinite(v).all() for v in results.values()),"results")
        save(path,sig=sig,**results)
        print("complete",tag,mode,flush=True)

def summarize(job):
    tag,mode=job
    with np.load(ROOT/f"rows_{tag}_{mode}.npz") as a:
        check(np.array_equal(a["sig"],digest()),"version")
        data={k:a[k] for k in METHODS}
    pairs={}
    for x,refs in (("release3",("keep3","plain3","fixed3","cauchy3","rand3","release2")),
                   ("keep1",("plain1","rand1","fixed1")),("release2",("plain3","fixed3","keep1"))):
        for y in refs:
            pairs[x+"_over_"+y]=c.compare(data[x],data[y])
    return tag+"_"+mode,dict(table={k:m.summarize(v) for k,v in data.items()},pairs=pairs)

def score():
    with ProcessPoolExecutor(int(os.getenv("AS_WORKERS",8))) as pool:
        table=dict(pool.map(summarize,product(SEEDS13,f.TAGS)))
    report("e13",groups=table,columns=m.COLUMNS,parents=N,seeds=SEEDS13,models=SEEDS)

if __name__=="__main__":
    verify()
    if sys.argv[1]=="make":
        with ProcessPoolExecutor(int(os.getenv("AS_WORKERS",14))) as pool:
            for j,_ in enumerate(pool.map(shard,product(SEEDS13,range(N//pd.BLOCK)))):
                if (j+1)%32==0:print("shards",j+1,flush=True)
    elif sys.argv[1]=="score":score()
    else:run(sys.argv[1])
