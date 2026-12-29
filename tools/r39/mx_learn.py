"""Fixed training plan; all methods share batches, windows, history and labels."""
import os,json
from mx_core import source_files
from mx_flow import DIR,Task,dep,result,verify_graph

NAMES=("hybrid","gru","attention","transformer","raw","residual","fonly","uonly")
SEEDSET=(39071,39072,39073)

def plan():
    verify_graph("folds",True)
    files=tuple(source_files())+("mx_linear.py","mx_pack.py","mx_roll.py","mx_belief.py",
        "mx_policy.py","mx_tasks.py",DIR/"folds/manifest.json",DIR/"folds/summary/done.json")
    jobs={"pilot_"+m:Task("mx_train.py",(m,39070,"pilot"),files=files,gpu=3000) for m in NAMES}
    for s in SEEDSET:
        for m in NAMES:
            jobs[m+"_"+str(s)]=Task("mx_train.py",(m,s,"fit"),("pilot_"+m,),gpu=7000)
    jobs["summary"]=Task("mx_learn.py",deps=tuple(jobs))
    return jobs

if __name__=="__main__":
    items=[json.loads((dep(k)/"result.json").read_text())for k in json.loads(os.environ["MX_DEPS"])]
    full=[r for r in items if r["seed"] in SEEDSET]
    assert len(full)==24 and all(i["train_records"]==12288 and i["steps"]==2304 and i["batch"]==2048 for i in full)
    result(dict(full=len(full),steps=sum(i["steps"] for i in full),trials=items))
