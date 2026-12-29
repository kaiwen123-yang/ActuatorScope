"""Reconstruct actual boundary costs for the already selected actions. No re-selection."""
from mx_descent import *
from mx_flow import verify
from collections import Counter
import csv

def plan():
    verify_graph("descent",True)
    files=tuple(source_files())+SCRIPTS+("mx_feedback.py","mx_counts.py","mx_space.py",
            "mx_descent.py","mx_margin.py",DIR/"descent/summary/done.json")
    z={f"eval{i}":Task("mx_interval.py",(i,),files=files)for i in range(0,ND,STEP)}
    z["summary"]=Task("mx_interval.py",("summary",),tuple(z))
    return z

def residual(tr,st,legal,x,ix,phase,du):
    v=action_roll(tr,x,SCHEDULE[tr.task][phase],st,legal,ix,GAIN,0.,du)
    g=x.geo.g0;y=v["y"]
    hand=np.c_[y[:,6:12]+g/plant.KT,y[:,12:18]+g]
    return np.r_[rms(hand,0),abs(hand).max(0),max(y[:,25])],v["all"]

def work(start,out):
    root=DIR/"descent"
    actions={m:np.load(verify(root/("m_"+m),False)/"plan.npz")["policy"][start:start+STEP]
             for m in ("linear","hybrid_pair","gru_pair","residual_pair")}
    log=[]
    p=verify(root/f"p{start}",False)
    with np.load(p/"legal.npz")as z:inp={k:v for k,v in z.items()}
    with np.load(p/"plant.npz")as z:states={k:v for k,v in z.items()}
    total=np.load(verify(root/f"s{start}",False)/"legs.npz")["score"][0]
    for j in range(STEP):
        data={k:v[j]for k,v in inp.items()}
        i=start+j
        for ix,(task,phase,side) in enumerate(ALL):
            tr=scenario(ROOT_D,i,task,side);obj=tr.arm()
            state=states["x"][j,ix],states["queue"][j,ix]
            force=task in ("pad","pull")
            base,y=residual(tr,state,data,obj,ix,phase,np.zeros((4,6),np.float32))
            np.testing.assert_array_equal(y,total[j,ix,0])
            for m,v in actions.items():
                for h in (1,2):
                    act=v[j,ix,h]
                    if not np.max(abs(act)):continue
                    r,a=residual(tr,state,data,obj,ix,phase,act)
                    idx=1+C_MODELS.index(m)*len(POLICIES)+h
                    np.testing.assert_array_equal(a,total[j,ix,idx])
                    danger=r>base+EPS
                    full=a[6:]>y[6:]+EPS
                    fullpeak=force and a[3]>y[3]+EPS
                    log.append(dict(parent=i,task=task,phase=phase,side=side,model=m,policy=POLICIES[h],
                        boundary=int(danger[:24].any() or (force and danger[24])),
                        full=int(full.any() or fullpeak),pressure=int(fullpeak),
                        rms=int(full[:12].any()),peak=int(full[12:].any()),
                        peak_only=int(full[12:].any() and not full[:12].any()),
                        max_I_rms=max(a[6:12]-y[6:12]),max_T_rms=max(a[12:18]-y[12:18]),
                        max_I_peak=max(a[18:24]-y[18:24]),max_T_peak=max(a[24:30]-y[24:30])))
    export(out/"rows.csv",log)
    result(dict(verified=len(log),baseline=STEP*16))

def reduce(out):
    rows=[]
    for key in json.loads(os.environ["MX_DEPS"]):
        with (dep(key)/"rows.csv").open()as f:rows.extend(csv.DictReader(f))
    summary=[]
    for m,task,policy in it.product(("linear","hybrid_pair","gru_pair","residual_pair"),TASKS,("guard","robust")):
        a=[row for row in rows if (row["model"],row["task"],row["policy"])==(m,task,policy)]
        table=Counter((int(r["boundary"]),int(r["full"])) for r in a)
        s=dict(task=task,model=m,policy=policy,changes=len(a),both_fail=table[1,1],
             boundary_only=table[1,0],interior_only=table[0,1],both_clear=table[0,0])
        for k in ("rms","peak","peak_only","pressure"):s[k]=sum(int(r[k])for r in a)
        for k in ("max_I_rms","max_T_rms","max_I_peak","max_T_peak"):
            s[k]=np.median([float(r[k]) for r in a]) if a else ""
        summary.append(s)
    export(out/"comparisons.csv",summary)
    result(dict(commands=len(rows),baseline=ND*16))

if __name__=="__main__":
    path=Path(os.environ["MX_OUT"])
    if sys.argv[1]=="summary":reduce(path)
    else:work(int(sys.argv[1]),path)
