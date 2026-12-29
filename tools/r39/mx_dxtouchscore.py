"""Locked checkpoint check: causal readout, response and intervention effects, synthetic only."""
from dx_touchscore import *
CLASSIC=("nominal","static","damped","balance","admittance")

def freeze(key,out):
    setup(40700)
    if key=="ridge":
        state,forecast=solve_ridge()
        save(out/"ridge.npz",state=state,forecast=forecast)
        result(dict(n=TOUCH["train"][1],width=len(state)))
    elif key=="references":
        x,_=contact_np("check",False)
        y={n:baseline_prediction(x,n)for n in CLASSIC}
        z=dict(np.load(dep("ridge")/"ridge.npz"))
        value,future=ridge_run(x,(z["state"],z["forecast"]))
        save(out/"pred.npz",**y,ridge=value,post=future)
        result(dict(methods=CLASSIC+("ridge",)))
    else:
        k,s=key.rsplit("_",1)
        x,_=contact_np("check",False)
        z,f,e=neural_prediction(x,k,int(s))
        assert np.isfinite(z).all()and np.isfinite(f).all()
        save(out/"pred.npz",state=z,post=f)
        result(dict(kind=k,seed=int(s),stream_max=e))

def score_check(out):
    _,t=contact_np("check",True)
    y,f=t["y"],t["post"]
    def calc(z,a=None):return force_errors(y,f,z,a)
    with np.load(dep("references")/"pred.npz")as v:
        d={k:calc(v[k])for k in CLASSIC}
        d["ridge"]=calc(v["ridge"],v["post"])
    errs=[]
    for k in NETS:
        a=[]
        for s in NET_SEEDS:
            path=dep(f"{k}_{s}")
            with np.load(path/"pred.npz")as v:a.append(calc(v["state"],v["post"]))
            errs.append(json.loads((path/"result.json").read_text())["stream_max"])
        d[k]=np.mean(a,axis=0)
    tests=charts(d,out)
    goal=np.array([targets(np.arange((t+1)*50,(t+5)*50),np.zeros(3),1.)[:,3].mean()for t in MOMENTS])
    loss=abs(f[...,1]-goal[:,None])
    result(dict(seed=TOUCH["check"][0],parents=TOUCH["check"][1],programs=C_DRIVER,materials=C_MATERIALS,
                paired=tests,methods=list(d),stream_max=max(errs),choices=OPTIONS.tolist(),goal=goal.tolist(),
                fixed_mean_error=float(loss[...,0].mean()),best_in_set=float(loss.min(-1).mean()),
                tries=np.prod(loss.shape).item()))

def plan():
    verify_graph("dxtouch",True);verify_graph("dxtouchfit",True)
    jobs={"ridge":Task("mx_dxtouchscore.py",("ridge",),files=CF_SCORE)}
    jobs["references"]=Task("mx_dxtouchscore.py",("references",),("ridge",))
    for kind in NETS:
        for s in NET_SEEDS:
            key=f"{kind}_{s}"
            jobs[key]=Task("mx_dxtouchscore.py",(key,))
    jobs["summary"]=Task("mx_dxtouchscore.py",("summary",),tuple(jobs))
    return jobs
if __name__=="__main__":
    tag=sys.argv[1];out=Path(os.environ["MX_OUT"])
    if tag=="summary":score_check(out)
    else:freeze(tag,out)
