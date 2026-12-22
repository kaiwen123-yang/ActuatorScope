"""E26B. Calibrate frozen models, test cross-joint rollouts, and compare physical only identification."""
from common import *
import jointnet as n, sense26 as s, engine26 as e, sixplant as a
import torch as t
from concurrent.futures import ProcessPoolExecutor
import sys
ROOT=e.ROOT/"validation"
ROOT.mkdir(exist_ok=True)
METHODS=("nominal","ls","irls","gn3",*n.MODES)
def artifact():
    return np.array([sha(Path(__file__)),*n.signature(),
            *[sha(n.packet(k,i)[0]) for k in n.MODES for i in SEEDS]])

def nonlinear(sim,cmd,obs,first,iterations=2):
    """Re-linearize around the previous point using normalized ridge and Cauchy weights."""
    x=first/s.D
    for _ in range(iterations):
        y,raw=s.probe(sim,cmd,x*s.D)
        mat=(raw*s.D/s.STD[:,None]).reshape(-1,12)
        err=((obs-y)/s.STD).reshape(-1)
        weight=1/(1+(err/1.5)**2)
        A=mat.T*weight
        d=np.linalg.solve(A@mat+.6*np.eye(12),A@err-.6*x)
        x=np.clip(x+d,-1.15,1.15)
    return x*s.D

@t.inference_mode()
def estimate(rows,views,modes=n.MODES):
    n.setup(3601)
    models={f"{k}_{seed}":n.model(k,seed) for k in modes for seed in SEEDS}
    check(all(not v[0].training for v in models.values()),"freeze")
    return {view:n.infer(rows,models,view) for view in views}

def prepare():
    result={}
    for split in ("cal","dev"):
        rows=s.data(split)
        vals=estimate(rows,n.VIEWS)
        for view,models in vals.items():
            save(ROOT/f"{split}_{view}.npz",sig=artifact(),**models)
        print("identification",split,len(rows["q"]),flush=True)

def readpred(split,view):
    with np.load(ROOT/f"{split}_{view}.npz") as z:
        check(np.array_equal(z["sig"],artifact()),"estimator")
        return {k:z[k] for k in z.files if k!="sig"}

def physical(job):
    split,block=job
    file=ROOT/f"gn_{split}_{block}.npz"
    ver=artifact()
    if file.exists():
        check(np.array_equal(np.load(file)["sig"],ver),"restart")
        return
    hist=np.load(s.ROOT/f"{split}_{block:04d}.npz")
    models={mode:np.load(ROOT/f"{split}_{mode}.npz") for mode in ("clean","burst","stale")}
    out={}
    for ix in range(s.BATCH):
        j=block*s.BATCH+ix
        mass,q,axis,truth,cmd,next_cmd=s.parent(s.SPLITS[split][0],j)
        np.testing.assert_array_equal(truth.flatten(),hist["truth"][ix])
        sim=e.Simulator(mass,q)
        for mode,pack in models.items():
            v=nonlinear(sim,cmd,hist[mode][ix],pack["ls"][j])
            out.setdefault("gn3_"+mode,[]).append(v)
    save(file,sig=ver,**{k:np.stack(x) for k,x in out.items()})

def response(job):
    # Independent future from a fresh common reset, using a different command and actual held force.
    block=job
    dest=ROOT/f"roll_{block}.npz"
    sig=artifact()
    if dest.exists():
        check(np.array_equal(np.load(dest)["sig"],sig),"stale rollout");return
    packs={m:np.load(ROOT/f"dev_{m}.npz") for m in ("clean","burst","stale")}
    phys=np.load(ROOT/f"gn_dev_{block}.npz")
    def measure(x):
        return np.stack([x[:,12:18],x[:,24:30],x[:,30:36]],2)
    rows={}
    for i in range(s.BATCH):
        j=block*s.BATCH+i
        mass,q,direction,truth,_,cmd=s.parent(s.SPLITS["dev"][0],j)
        sim=e.Simulator(mass,q)
        ext=np.zeros((len(cmd),3));ext[60:185]=direction*7.
        ref=measure(sim.run(truth,cmd,4,ext=ext))
        for mode,p in packs.items():
            for k in ("nominal","ls","irls","gn3",*[f"{m}_{s0}" for m in ("plain","B","random") for s0 in SEEDS]):
                d=phys["gn3_"+mode][i] if k=="gn3" else p[k][j]
                pred=measure(sim.run(d.reshape(2,6),cmd,2,ext=ext))
                err=np.abs(pred-ref).mean(0)*[1000,1000,1]
                peak=abs(abs(pred).max(0)-abs(ref).max(0))*[1000,1000,1]
                rows.setdefault(mode+"_"+k,[]).append(np.column_stack([err,peak[:,1:]]))
    save(dest,sig=sig,**{k:np.stack(v) for k,v in rows.items()})

def score():
    sig=artifact();metrics={};forecast={};limits={}
    for split in ("cal","dev"):
        a0=s.data(split)
        arr=[np.load(ROOT/f"gn_{split}_{i}.npz") for i in range(s.SPLITS[split][1]//s.BATCH)]
        check(all(np.array_equal(v["sig"],sig) for v in arr),"physical receipt")
        for view in ("clean","burst","stale"):
            data=readpred(split,view)
            data["gn3"]=np.concatenate([v["gn3_"+view] for v in arr])
            if split=="dev":
                scores=[np.load(ROOT/f"roll_{i}.npz") for i in range(len(arr))]
                check(all(np.array_equal(v["sig"],sig) for v in scores),"rollout receipt")
                metrics[view]={};forecast[view]={}
            for key in METHODS:
                kinds=[f"{key}_{seed}" for seed in SEEDS] if key in n.MODES else [key]
                x=np.stack([data[k] for k in kinds])
                diff=abs(x-a0["truth"][None])
                bound=np.quantile(diff,.95,axis=1,method="higher")
                if split=="cal":
                    limits[view+"_"+key]=bound
                    continue
                radius=limits[view+"_"+key]
                metrics[view][key]=dict(mae=diff.mean((0,1)).tolist(),mean=diff.reshape(-1,2,6).mean((0,2)).tolist(),
                    calibrated95=radius.mean(0).tolist(),coverage=(diff<=radius[:,None]).mean((0,1)).tolist(),
                    joint_coverage=float((diff<=radius[:,None]).all(2).mean()))
                if key in ("nominal","ls","irls","gn3","B","plain","random"):
                    val=np.stack([np.concatenate([v[view+"_"+k] for v in scores]) for k in kinds])
                    check(val.shape[1:]==(1024,6,5) and np.isfinite(val).all(),"valid forecast")
                    forecast[view][key]=dict(joints=val.mean((0,1)).tolist(),means=val.mean((0,1,2)).tolist())
    save(ROOT/"limits.npz",sig=sig,**limits)
    report("e26b",models=15,training_parents=6144,validation=1024,calibration=1024,models_by_view=metrics,
           forecast=forecast,units=["angle_mrad","current_mA","shaft_Nm","peak_mA","peak_shaft_Nm"])
if __name__=="__main__":
    verify()
    if sys.argv[1]=="prepare":prepare()
    elif sys.argv[1]=="score":score()
    else:
        e.compile_engine()
        with ProcessPoolExecutor(int(os.getenv("AS_WORKERS",16))) as pool:
            tasks=[(key,i) for key in ("dev","cal") for i in range(32)]
            for j,_ in enumerate(pool.map(physical,tasks)):
                if (j+1)%8==0:print("GN",j+1,flush=True)
            for j,_ in enumerate(pool.map(response,range(32))):
                if (j+1)%8==0:print("roll",j+1,flush=True)
