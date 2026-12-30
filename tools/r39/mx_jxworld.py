"""New balanced mechanism, environment and command interventions. Nothing from evaluation is used for fitting."""
from dx_factordata import (
    FA_FILES, FA_DRIVE, fa_setting, fa_conditions, fork_session, OCT_CELLS, trial,
    calibrate, plant, pack, LEN_D, np,
)
import os, sys, json
from pathlib import Path
from mx_flow import Task, DIR, result, dep, verify, verify_graph
from dx_duet import save
from collections import Counter

ROOT_J=4020011
PARENTS_J=384
BLOCK_J=8
WORLD_FILES=tuple(dict.fromkeys(FA_FILES+("mx_dxfactordata.py",DIR/"dxfactordata/summary/done.json")))

def physical_parent(i,seed=ROOT_J,check=False):
    family,material,load,control,mode=fa_setting(seed,i,"check")
    tr=trial(seed,i,family,material,strength=load)
    z,j=calibrate(tr)
    X=[];Y=[];tags=[];wire=[]
    for a,(d,e,u)in enumerate(OCT_CELLS):
        c,probe,start,trigger=fa_conditions(tr,seed,i,"check",d,e)
        x,y,cmd=fork_session(tr,z,j,c,control,probe*u)
        if check and a in (0,7):
            q=fa_conditions(tr,seed,i,"check",d,e)[0]
            obs,t,act=fork_session(tr,z,j,q,control,probe*u,forks=False)
            for k in obs:np.testing.assert_array_equal(x[k],obs[k])
            np.testing.assert_array_equal(y["state"],t["state"])
            np.testing.assert_array_equal(act,cmd)
        for name,raw in x.items():
            if u:
                limit=trigger-1 if name in ("act","forecast")else trigger+1
                np.testing.assert_array_equal(raw[:limit],X[a-1][name][:limit])
            if e:np.testing.assert_array_equal(raw[:start],X[a-2][name][:start])
            if d:np.testing.assert_array_equal(raw[:c["start"]],X[a-4][name][:c["start"]])
        if u:
            np.testing.assert_array_equal(cmd[:trigger],wire[-1][:trigger])
            assert abs(cmd-wire[-1]).max()>1.e-8
        X.append(x);Y.append({k:y[k]for k in ("state","theta","response")})
        tags.append([i,d,e,u,start,trigger,c["start"]]);wire.append(cmd)
    plant.robot.cache_clear()
    return pack(X),pack(Y),np.asarray(tags)

def generate(first,out):
    data=[];truth=[];ids=[]
    for i in range(first,first+BLOCK_J):
        x,y,m=physical_parent(i,check=i<8)
        data.append(x);truth.append(y);ids.append(m)
        print(i,flush=True)
    a,b=pack(data),pack(truth)
    assert all(np.isfinite(z).all()for z in (*a.values(),*b.values()))
    save(out/"inputs.npz",**{n:q.astype("f")for n,q in a.items()})
    save(out/"truth.npz",**{n:q.astype("f")for n,q in b.items()},meta=np.stack(ids))
    result(dict(first=first,parents=len(data),ids=[int(q[0,0])for q in ids],
        separate_starts=int(sum(q[0,4]!=q[0,5]for q in ids)),maxforce=float(b["state"][...,0].max())))

def parts():
    return ["p"+str(i)for i in range(0,PARENTS_J,BLOCK_J)]

def finish():
    records=[json.loads((dep(n)/"result.json").read_text())for n in parts()]
    assert sum([q["ids"]for q in records],[])==list(range(PARENTS_J))
    counts=Counter(fa_setting(ROOT_J,i,"check")for i in range(PARENTS_J))
    assert len(counts)==96 and set(counts.values())=={4}
    result(dict(seed=ROOT_J,n=PARENTS_J,cells=OCT_CELLS,trajectories=PARENTS_J*8,packets=PARENTS_J*8*LEN_D,
           candidate_evaluations=PARENTS_J*8*LEN_D*3,no_branch_checks=16,
           separate_onset=sum(q["separate_starts"]for q in records),classes=len(counts),replicates=4,
           peak_observed_N=max(q["maxforce"]for q in records)))

def plan():
    verify_graph("dxfactordata",True)
    jobs={n:Task("mx_jxworld.py",(int(n[1:]),),files=WORLD_FILES)for n in parts()}
    jobs["summary"]=Task("mx_jxworld.py",("summary",),tuple(jobs))
    return jobs

if __name__=="__main__":
    if sys.argv[1]=="summary":finish()
    else:generate(int(sys.argv[1]),Path(os.environ["MX_OUT"]))
