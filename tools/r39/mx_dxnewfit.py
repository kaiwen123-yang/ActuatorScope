"""Clean rerun of the DX7 comparison with training and reduction as separate tasks.

Reuses the training worker; avoids the historical summary mismatch entirely.
"""
import json
from mx_dxshapefit import ALT,SEEDS,base,read_shape,FILES_SHAPE
from mx_dxratetable import *
from mx_flow import *
CODE=MF+FILES_SHAPE+("mx_dxratetable.py","mx_dxshapefit.py",DIR/"dxrateeval/summary/done.json")

def checked_model(folder,kind,s,device):
    r=json.loads((folder/"result.json").read_text())
    assert r["updates"]==base.STEPS and r["seed"]==s and r["kind"]==kind
    with np.load(folder/"progress.npz")as p:
        assert p["history"].shape==(r["updates"],2)and np.isfinite(p["history"]).all()
    return base.load_net(folder,kind,device)

def infer(folder,kind,seed,out):
    base.setup(seed)
    model=checked_model(folder,kind,seed,"cuda")
    x=base.tens(read_shape("check","packets",base.INPUTS))
    vals=[]
    with base.torch.inference_mode():
        for j in range(0,len(x["q"]),80):
            pred,cmd,_=model({k:v[j:j+80]for k,v in x.items()})
            vals.append(pred.cpu().numpy())
    y=np.concatenate(vals)
    assert abs(y[::5]-y[4::5]).max()<1.e-5
    scores=score_shape(y,read_shape("check","labels",("Y",))["Y"])
    assert np.isfinite(scores).all()
    save(out/"scores.npz",scores=scores)
    result(dict(kind=kind,seed=seed,n=len(y)))

def plan(replay=False):
    verify_graph("dxshape",True)
    verify_graph("dxrateeval",True)
    jobs={}
    if replay:verify_graph("dxshapeaudit",True)
    for s in SEEDS:
        for k in ALT:
            g=f"w_{k}_{s}"
            extra=CODE
            if replay:extra=extra+(DIR/"dxshapefit"/g/"done.json",)
            else:jobs[g]=Task("mx_dxshapefit.py",(k,s),files=CODE,gpu=5200)
            jobs[f"e_{k}_{s}"]=Task("mx_dxnewfit.py",("check"if replay else "infer",k,s),
                                      ()if replay else (g,),files=extra,gpu=3200)
    jobs["summary"]=Task("mx_dxnewfit.py",("summary",),tuple(jobs))
    return jobs

def make_table(out):
    data,raw=summary_data("dxrateeval")
    for k in ALT:
        v=[]
        for s in SEEDS:
            a=np.load(dep(f"e_{k}_{s}")/"scores.npz")["scores"]
            raw[f"{k}_{s}"]=a;v.append(a)
        data[k]=np.mean(v,0)
    export(out/"errors.csv",tabulate(data))
    export(out/"pairs.csv",compare(data))
    export(out/"seeds.csv",[r for r in tabulate(raw)if r["ms"]==200 and r["metric"]in ("P2","P2_action")])
    result(dict(models=list(data),fits=len(raw),n=FOLDS["check"][1]))

if __name__=="__main__":
    out=Path(os.environ["MX_OUT"])
    if sys.argv[1]=="summary":make_table(out)
    else:
        mode,k,s=sys.argv[1:];g=f"w_{k}_{s}"
        folder=verify(DIR/"dxshapefit"/g)if mode=="check"else dep(g)
        infer(folder,k,int(s),out)
