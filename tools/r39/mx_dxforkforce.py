"""New data for policy-conditioned contact. No hardware, no retrospective command as a prediction feature."""
import json
from dx_forkforce import *
FORCE_FOLDS={"train":(4018101,4096),"tune":(4018102,192),"cal":(4018103,256),"check":(4018104,256)}
B_FORCE=16
def ffblocks(k):return [f"{k}{i}"for i in range(0,FORCE_FOLDS[k][1],B_FORCE)]

def test_case(i,nets):
    seed=4018050
    family=C_DRIVER[i%4]
    tr=trial(seed,i,family,PHASES[i%3])
    z,j=calibrate(tr)
    planned=np.random.default_rng([seed,i,1]).integers(0,M_N,len(FORK_TICKS))
    r,l,u=warm_record(tr,z,j,nets,planned)
    rec0,_,u0=warm_record(tr,z,j,nets,planned,False)
    np.testing.assert_array_equal(r["x"],rec0["x"])
    np.testing.assert_array_equal(u,u0)
    slot=i%len(FORK_TICKS);k=FORK_TICKS[slot]
    change=planned.copy();change[slot]=(change[slot]+2)%M_N
    a,b,v=warm_record(tr,z,j,nets,change)
    for name,arr in a.items():
        end=k+1 if name=="x"else slot+1
        np.testing.assert_array_equal(arr[:end],r[name][:end])
    np.testing.assert_array_equal(u[:k+1],v[:k+1])
    # A second replay consumes only the issued tape. Every realized successor matches
    # its corresponding same-state counterfactual, without using it to train a controller.
    o=tr["sim"];o.restore(tr["initial"])
    tape=np.repeat(u,50,axis=0)
    result0=o.step(tape,tr["real"][:MSEC])
    diff=[]
    for n,t in enumerate(FORK_TICKS):
        lo=(t+1)*50;hi=lo+4*50
        actual=attach_grade(result0[lo:hi],tr["ref"]["request"][lo:hi])
        diff.append(float(abs(l[n,planned[n]]-actual).max()))
    assert max(diff)<1.e-8
    return max(diff)

def worker(split,first,out):
    seed,n=FORCE_FOLDS[split]
    networks=get_contact_models()
    xs=[];labels=[];posterior=[]
    for i in range(first,first+B_FORCE):
        v,y,pr=record_parent(split,seed,i,networks)
        xs.append(v);labels.append(y);posterior.append(pr)
        plant.robot.cache_clear()
        if i%4==3:print(split,i,flush=True)
    x=pack(xs);y=np.stack(labels)
    assert all(np.isfinite(a).all()for a in x.values())and np.isfinite(y).all()
    assert x["x"].shape[-2:]==(LC,136)and x["ctx"].shape[-2:]==(12,25)
    assert x["physical"].shape==y.shape and y.shape[-3:]==(12,M_N,DIM_F)
    save(out/"input.npz",**{k:v.astype("f")for k,v in x.items()})
    save(out/"post.npz",y=y.astype("f"))
    save(out/"device.npz",**pack(posterior))
    result(dict(fold=split,first=first,n=len(xs),records=int(np.prod(y.shape[:2])),branches=int(np.prod(y.shape[:-1]))))

def plan():
    verify_graph("dxpress",True)
    files=FORKFILES+(DIR/"dxpress/summary/done.json",)
    tests={f"test{i}":Task("mx_dxforkforce.py",("test",i),files=files)for i in range(0,36,3)}
    jobs=dict(tests)
    for split in FORCE_FOLDS:
        for j,key in enumerate(ffblocks(split)):jobs[key]=Task("mx_dxforkforce.py",(split,j*B_FORCE),tuple(tests))
    jobs["summary"]=Task("mx_dxforkforce.py",("summary",),tuple(jobs))
    return jobs
if __name__=="__main__":
    k=sys.argv[1];out=Path(os.environ["MX_OUT"])
    if k=="summary":
        allrows=[json.loads((dep(s)/"result.json").read_text())for s in json.loads(os.environ["MX_DEPS"])]
        counts={split:{q:sum(r[q]for r in allrows if r.get("fold")==split)for q in ("n","records","branches")}
                for split in FORCE_FOLDS}
        assert all(counts[q]["n"]==v[1]for q,v in FORCE_FOLDS.items())
        result(dict(folds=FORCE_FOLDS,data=counts,actions=MENU.tolist(),slots=FORK_TICKS,checks=36,
                    max_replay_error=max(v["test"]for v in allrows if "test"in v)))
    elif k=="test":
        first=int(sys.argv[2]);w=get_contact_models()
        result(dict(first=first,test=max(test_case(i,w)for i in range(first,first+3))))
    else:worker(k,int(sys.argv[2]),out)
