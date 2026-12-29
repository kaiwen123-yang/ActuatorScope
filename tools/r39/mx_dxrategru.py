"""Score fixed, equal-data GRU and electromechanical rollouts under transfer to new laws."""
import json
from mx_dxshapefit import *
from dx_ratemetrics import *

def plan():
    verify_graph("dxshapeaudit",True);verify_graph("dxshape",True)
    track=MF+FILES_SHAPE+("mx_dxshapefit.py","mx_dxshapeaudit.py",DIR/"dxshapeaudit/summary/done.json")
    jobs={f"{k}_{s}":Task("mx_dxrategru.py",(k,s),files=track,gpu=3400)for k in ALT for s in SEEDS}
    jobs["summary"]=Task("mx_dxrategru.py",("summary",),tuple(jobs))
    return jobs
def evaluate(kind,seed,out):
    base.setup(seed)
    folder=verify(DIR/"dxshapefit"/f"w_{kind}_{seed}")
    model=base.load_net(folder,kind,"cuda")
    x=base.tens(read_shape("check","packets",base.INPUTS))
    forecasts=[]
    with base.torch.inference_mode():
        for j in range(0,len(x["q"]),80):
            v={k:a[j:j+80]for k,a in x.items()}
            y,u,m=model(v)
            assert (u[:,:,0]-v["u"][:,None,-1]).abs().max()<1.e-6
            forecasts.append(y.cpu().numpy())
    pred=np.concatenate(forecasts)
    err=float(abs(pred[::5]-pred[4::5]).max())
    assert err<1.e-5
    y=read_shape("check","labels",("Y",))["Y"]
    a=score_shape(pred,y)
    assert np.isfinite(a).all()
    save(out/"scores.npz",scores=a)
    result(dict(kind=kind,seed=seed,twin_error=err,forecasts=len(y)*8))

if __name__=="__main__":
    out=Path(os.environ["MX_OUT"])
    if sys.argv[1]=="summary":
        keys=list(json.loads(os.environ["MX_DEPS"]))
        stack=np.stack([np.load(dep(k)/"scores.npz")["scores"]for k in keys])
        save(out/"scores.npz",scores=stack)
        result(dict(order=keys,programs=EVAL_SHAPES,n=FOLDS["check"][1]))
    else:evaluate(sys.argv[1],int(sys.argv[2]),out)
