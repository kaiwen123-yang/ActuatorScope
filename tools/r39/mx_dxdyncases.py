"""Predict the same actions at two natural cuts. Diagnose transfer beyond static recalibration."""
import json
from scipy.stats import t as student
from mx_dxdynamics import *
from dx_ratemetrics import VARS
from dx_bench import BANDS,UNITS
STEP_N=4
D_GROUPS=("blind","observed","paired","extra","linear")
D_SEEDS=(40601,40602,40603)
D_CONFIRM=PARTS["check"][1]
FIXED=("static","joint_ls","joint_ls3")
D_TRIALS=FIXED+tuple(f"{k}_{s}"for k in D_GROUPS for s in D_SEEDS)
D_REPORTED=FIXED+D_GROUPS

def ensure(out):
    from dx_dynlearn import torch,setup,get_network
    setup(0)
    raw=[]
    for key in chunks("check"):
        with np.load(verify(DIR/"dxdynamics"/key)/"samples.npz")as f:raw.append(f["x"])
    x=np.concatenate(raw)
    outcode=[]
    with torch.inference_mode():
        for kind in D_GROUPS:
            for s in D_SEEDS:
                model=get_network(kind,s)
                a=model(torch.tensor(x,dtype=torch.float32)).numpy()
                outcode.append(a)
    v=np.stack(outcode,axis=2)
    assert v.shape==(D_CONFIRM*len(TEST_LAWS),2,15,4)and np.isfinite(v).all()
    assert abs(v).max()<=1.45
    save(out/"net.npz",v=v.astype(float))
    result(dict(methods=D_TRIALS,rows=len(v),program_tags=False))

def dentry(first):
    group=first//CELL*CELL
    take=slice((first-group)*4,(first-group+STEP_N)*4)
    path=verify(DIR/"dxdynamics"/f"check{group}")
    with np.load(path/"samples.npz")as f:v={k:f[k][take]for k in f}
    code=np.load(dep("weights")/"net.npz")["v"][4*first:4*(first+STEP_N)]
    return v,code

def prepare_physical(d,co,geo,info,w):
    static=info["z"],np.zeros(4)
    mode=int(info["mode"])
    joint=execute_code(info,np.clip(info["direct"],-1.45,1.45),True,True)
    refined=joint
    for _ in range(2):
        q=current_profile(d,co,geo,refined[0],mode,refined[1])
        refined=execute_code(q,np.clip(q["direct"],-.6,.6),True,True)
    learned=[execute_code(info,w[j],not key.startswith("blind"))for j,key in enumerate(D_TRIALS[3:])]
    z,g=zip(*[static,joint,refined,*learned])
    return dict(z=np.stack(z),gamma=np.stack(g),mode=np.asarray(mode),eigen=np.linalg.eigvalsh(info["gram"]))

def preseal(first,out):
    v,code=dentry(first)
    z=[]
    for j in range(first,first+STEP_N):
        shared=common(PARTS["check"][0],j,0)
        for f in TEST_LAWS:
            s=len(z)//2
            items,obj=obtain(PARTS["check"][0],j,f,shared)
            co=compile_geo(items[0][0])
            for slot,(d,st,eta)in enumerate(items):
                info={k:a[s,slot]for k,a in v.items()}
                z.append(prepare_physical(d,co,shared[0],info,code[s,slot]))
        plant.robot.cache_clear()
    t=pack(z)
    assert np.isfinite(t["z"]).all()and np.isfinite(t["gamma"]).all()
    save(out/"estimates.npz",**t)
    result(dict(first=first,entries=len(z)))

def evaluate_series(d,z,g,m):
    obj=DynamicArm(d["q"],z,m,g)
    issued=np.repeat(d["u"][:-1],50,axis=0)
    obj.step(issued,env_for(0,len(issued)))
    return branch_labels(d,obj,obj.state(),None)

def eight_error(y,y0):
    # State at 750 or 1650 is before the first editable command. Do not count it.
    err=(y-y0)[:,1:]
    def metric(a):return np.array([rms(a[...,lo:hi])for lo,hi in BANDS])*UNITS
    return np.stack((metric(err),metric(err[1:]-err[:1])))

def actual_scores(first,out):
    priors=dict(np.load(dep(f"s{first}")/"estimates.npz"))
    rows=[];late=[]
    for j in range(first,first+STEP_N):
        shared=common(PARTS["check"][0],j,0)
        for f in TEST_LAWS:
            items,obj=obtain(PARTS["check"][0],j,f,shared)
            early_idx=len(rows)
            for slot,(d,s,eta)in enumerate(items):
                v=at(priors,len(rows))
                truth=branch_labels(d,obj,s,eta)
                def assess(t,k):
                    a=evaluate_series(d,t["z"][k],t["gamma"][k],int(t["mode"]))
                    return eight_error(a,truth)
                rows.append(np.stack([assess(v,k)for k in range(len(D_TRIALS))]))
                if slot:
                    r=at(priors,early_idx)
                    late.append(np.stack([assess(r,k)for k in (0,2,9,10,11)]))
                plant.robot.cache_clear()
        print(j,len(rows),flush=True)
    a=np.stack(rows).reshape(STEP_N,4,2,len(D_TRIALS),2,len(VARS))
    b=np.stack(late).reshape(STEP_N,4,5,2,len(VARS))
    assert np.isfinite(a).all()and np.isfinite(b).all()
    save(out/"scored.npz",scores=a,stale=b)
    result(dict(first=first,parents=STEP_N))

def gather(out):
    def join(file,which,key):
        return np.concatenate([np.load(dep(f"{which}{j}")/file)[key]for j in range(0,D_CONFIRM,STEP_N)])
    v=join("scored.npz","a","scores")
    t=join("scored.npz","a","stale")
    eig=join("estimates.npz","s","eigen").reshape(D_CONFIRM,4,2,4)
    rows=[];pairs=[];eigenvalues=[]
    for i,when in enumerate(SLOTS):
        series={k:v[:,:,i,j]for j,k in enumerate(FIXED)}
        for k in D_GROUPS:
            sel=[j for j,name in enumerate(D_TRIALS)if name.startswith(k+"_")]
            assert len(sel)==3
            series[k]=v[:,:,i][:,:,sel].mean(2)
        if i==1:series.update(static_frozen=t[:,:,0],ls3_frozen=t[:,:,1],paired_frozen=t[:,:,2:].mean(2))
        for j,f in enumerate(TEST_LAWS):
            for k,val in series.items():
                for p,name in enumerate(("absolute","effect")):
                    rows.append(dict(cut=when*50,drive=f,method=k,metric=name,parents=D_CONFIRM,
                                     **dict(zip(VARS,val[:,j,p].mean(0)))))
            eigenvalues.append(dict(cut=when*50,drive=f,n=D_CONFIRM,rank_mean=((eig[:,j,i]>3.).sum(-1)).mean(),
                  max_median=np.median(eig[:,j,i,-1]),second_median=np.median(eig[:,j,i,-2])))
        comparisons=[("paired",k)for k in ("static","joint_ls","joint_ls3","observed","blind","linear")]
        comparisons.append(("extra","paired"))
        if i:comparisons.extend([("paired","paired_frozen"),("static","static_frozen"),("joint_ls3","ls3_frozen")])
        for lhs,rhs in comparisons:
            for j,f in enumerate(TEST_LAWS):
                for q,u in ((1,0),(1,1),(1,3),(1,6),(0,0),(0,1),(0,3),(0,4)):
                    diff=(series[lhs]-series[rhs])[:,j,q,u]
                    pairs.append((dict(cut=when*50,drive=f,method=lhs,base=rhs,metric=("absolute","effect")[q],
                                      output=VARS[u],n=len(diff)),diff))
    stats=[]
    for info,d in pairs:
        w=student.ppf(1.-.025/len(pairs),len(d)-1)*d.std(ddof=1)/np.sqrt(len(d))
        stats.append(dict(**info,diff=d.mean(),lo=d.mean()-w,hi=d.mean()+w,better=int(sum(d<0))))
    export(out/"errors.csv",rows)
    export(out/"pairs.csv",stats)
    export(out/"evidence.csv",eigenvalues)
    result(dict(seed=PARTS["check"][0],n=D_CONFIRM,times=SLOTS,candidates=D_TRIALS,programs=TEST_LAWS,
                paired=len(stats),causal=True))

def plan():
    from dx_dynlearn import DFILES
    verify_graph("dxdynamics",True);verify_graph("dxdynlearn",True)
    jobs={"weights":Task("mx_dxdyncases.py",("weights",),files=DFILES+("mx_dxdynlearn.py",DIR/"dxdynlearn/summary/done.json"))}
    for i in range(0,D_CONFIRM,STEP_N):
        jobs[f"s{i}"]=Task("mx_dxdyncases.py",("pre",i),("weights",))
        jobs[f"a{i}"]=Task("mx_dxdyncases.py",("actual",i),(f"s{i}",))
    jobs["summary"]=Task("mx_dxdyncases.py",("summary",),tuple(jobs))
    return jobs
if __name__=="__main__":
    k=sys.argv[1];out=Path(os.environ["MX_OUT"])
    if k=="weights":ensure(out)
    elif k=="summary":gather(out)
    elif k=="pre":preseal(int(sys.argv[2]),out)
    elif k=="actual":actual_scores(int(sys.argv[2]),out)
