"""Pilot using only 96 parents from the training distribution. No pilot weights used downstream."""
from zt_quality import *
from pathlib import Path
import os,sys
def execute(k,out):
    model,s,z=training(k,52177,None,steps=600,num=72,keep=False)
    x,t=timed_trace("fit",96,frame=k=="frame")
    q=encode({key:v[72:]for key,v in x.items()})
    r=predict(q,[(model.cuda().eval(),s)],"cuda")
    np.savez(out/"pred.npz",**r)
    result(z)
def report(out):
    x,t=timed_trace("fit",96,gradient=False)
    x={k:v[72:]for k,v in x.items()};t={k:v[72:]for k,v in t.items()}
    m={"physics":natural(x),"tangent":natural(x,3)}
    train=[]
    for k in VARIANTS:
        m[k]=dict(np.load(dep(k)/"pred.npz"))
        train.append(json.loads((dep(k)/"result.json").read_text()))
    tables=evaluate("pilot",m,t)
    for key,arr in zip(("scores","signs","pairs"),tables):export(out/(key+".csv"),arr)
    export(out/"training.csv",train)
    result(dict(fit=72,diagnosis=24,steps=4200,from_training=True))
def plan():
    src=QF+inputs_for("fit",96)
    jobs={k:Task("mx_ztpilot.py",(k,),files=src,gpu=7000)for k in VARIANTS}
    jobs["summary"]=Task("mx_ztpilot.py",("summary",),tuple(jobs))
    return jobs
if __name__=="__main__":
    out=Path(os.environ["MX_OUT"])
    if sys.argv[1]=="summary":report(out)
    else:execute(sys.argv[1],out)
