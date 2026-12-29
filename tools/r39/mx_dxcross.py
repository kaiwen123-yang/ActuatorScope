"""A separate set of trajectories for fitting post-hoc, frozen-world action heads.
No pairing with B-training parent IDs. The same legal inference packet as the main experiments.
"""
from mx_dxduet import *
C_FOLDS={"train":(4018801,2048,16),"tune":(4018802,160,16),"test":(4018803,192,8)}
F_CROSS=D_SIGNED+("mx_dxduet.py",DIR/"dxduet/summary/done.json")
def chunks_c(split):
    seed,n,step=C_FOLDS[split]
    return [f"{split}{i}"for i in range(0,n,step)]
def generate_cross(split,first,out):
    seed,n,b=C_FOLDS[split]
    x=[];z=[];meta=[]
    for i in range(first,first+b):
        features,t,m=build_courses(seed,i,split)
        x.append(features);z.append(t);meta.append(m)
        print(i,flush=True)
    x=pack(x);z=pack(z);m=np.stack(meta)
    assert tuple(x)==X_D and tuple(z)==Y_D
    assert all(np.isfinite(a).all()for a in (*x.values(),*z.values()))
    save(out/"legal.npz",**{k:v.astype("f")for k,v in x.items()})
    save(out/"targets.npz",**{k:v.astype("f")for k,v in z.items()},meta=m)
    result(dict(split=split,seed=seed,n=b,first=first,rows=int(z["clip"].size),
              conditions=np.bincount(m[...,0].ravel(),minlength=len(CASES_D)).tolist()))
def finish_cross():
    records={}
    for split,(seed,n,b)in C_FOLDS.items():
        parts=[json.loads((dep(k)/"result.json").read_text())for k in chunks_c(split)]
        cnt=np.sum([r["conditions"]for r in parts],axis=0)
        assert cnt[0]==n and sum(r["n"]for r in parts)==n
        records[split]=dict(n=n,seed=seed,packets=sum(r["rows"]for r in parts),cases=dict(zip(CASES_D,cnt.tolist())))
    result(records)
def plan():
    verify_graph("dxduet",True)
    assert not {v[0]for v in C_FOLDS.values()}.intersection(v[0]for v in DATA_D.values())
    jobs={}
    for split,(_,n,b)in C_FOLDS.items():
        for i in range(0,n,b):
            jobs[f"{split}{i}"]=Task("mx_dxcross.py",(split,i),files=F_CROSS)
    jobs["summary"]=Task("mx_dxcross.py",("summary",),tuple(jobs))
    return jobs
if __name__=="__main__":
    k=sys.argv[1]
    if k=="summary":finish_cross()
    else:generate_cross(k,int(sys.argv[2]),Path(os.environ["MX_OUT"]))
