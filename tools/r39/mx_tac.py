from mx_tabfit import (F,VARIANTS,FOLDS,SEEDS,STEPS,inputs,read,DIR,TOP,Task,verify,dep,result,export,
           Path,np,json,os,sys,net,key)
from tac_policy import firstfit,calibration,labels,value
MODEL=tuple(DIR/"tabfit"/key(k,-1,s)/"done.json"for k in VARIANTS for s in SEEDS)
FILES=F+MODEL+("mx_tac.py","tac_policy.py","mx_tabfit.py",TOP/"experiments/r39/tac_plan.md",DIR/"tabfit/summary/done.json")
def plan():
    return {"summary":Task("mx_tac.py",files=FILES+inputs("fit")+inputs("cal"))}
def controller():
    models0={k:net(k) for k in VARIANTS}
    with np.load(verify(DIR/"tac/summary")/"start.npz")as f:prior=dict(f)
    return prior,models0
if __name__=="__main__":
    out=Path(os.environ["MX_OUT"])
    x=read("fit")
    with np.load(verify(DIR/"tabfit/summary")/"crossfit.npz")as f:oof=dict(f)
    prior=firstfit(x["pre"],oof,x["labels"])
    np.savez(out/"start.npz",**prior)
    models0={k:net(k)for k in VARIANTS}
    rows,g=calibration(read("cal"),None,prior,models0)
    assert g<2.e-4
    export(out/"choices.csv",rows)
    scales=[]
    for k in VARIANTS:
        q=prior["offset_"+k].reshape(2,2)
        scales.append(dict(model=k,positive_blind=q[0,0],positive_seen=q[0,1],
             negative_blind=q[1,0],negative_seen=q[1,1]))
    export(out/"effects.csv",scales)
    result(dict(parents=len(x["pre"]),holdout=FOLDS,calibrated=len(rows),single_gap=g))
