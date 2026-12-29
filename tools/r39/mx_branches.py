"""Disjoint intervention data for supervised action-effect learning. Never reads cross outcomes."""
from mx_fork import *
from mx_flow import Task,verify_graph
import json,os,sys

SPECS={"fit":(3992200,768),"dev":(3992201,128)}
def plan():
    common=tuple(source_files())+tuple(f"mx_{x}.py"for x in ("linear","roll","policy","tasks","fork"))
    jobs={}
    for mode,(seed,n) in SPECS.items():
        for i in range(0,n,8):
            jobs[f"{mode}_{i}"]=Task("mx_branches.py",(mode,seed,i,i+8),files=common)
    jobs["summary"]=Task("mx_branches.py",("summary",),tuple(jobs))
    return jobs

def make(mode,seed,start,end):
    out=Path(os.environ["MX_OUT"])
    # Training labels generated for all arms independently of prediction or choice.
    import tempfile
    for i in range(start,end):
        data,state=prepare(seed,i)
        with tempfile.TemporaryDirectory(dir=out) as tmp:
            d=Path(tmp)
            save(d/"legal.npz",**{k:v[None]for k,v in data.items()})
            save(d/"plant.npz",**{k:v[None]for k,v in state.items()})
            z=execute(seed,i,d,i)
            x={k:v.astype("f") for k,v in z.items()}
            save(out/f"p{i}.npz",**data,**x)
        print(mode,i,len(ALL)*len(LAW)*len(OPTIONS),flush=True)
    result(dict(mode=mode,seed=seed,start=start,n=end-start,trials=(end-start)*160))

if __name__=="__main__":
    if sys.argv[1]=="summary":
        stats=[]
        for key in json.loads(os.environ["MX_DEPS"]):
            stats.append(json.loads((dep(key)/"result.json").read_text()))
        result({mode:dict(roots=sum(r["n"] for r in stats if r["mode"]==mode),
                     trials=sum(r["trials"] for r in stats if r["mode"]==mode))for mode in SPECS})
    else:make(sys.argv[1],*map(int,sys.argv[2:5]))
