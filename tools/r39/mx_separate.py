"""Mechanism checks on the already used wave. No changes to the main comparisons."""
from mx_roll import *
from mx_flow import verify,verify_graph,Task
from mx_counts import BURDEN
from mx_axis import collect

def plan():
    verify_graph("wave",True)
    shared=tuple(source_files())+("mx_counts.py","mx_roll.py","mx_policy.py","mx_tasks.py","mx_axis.py",
        DIR/"wave/manifest.json",DIR/"wave/summary/done.json")
    jobs={"axischeck":Task("mx_separate.py",("axis",),files=shared)}
    for i in range(16):
        jobs[f"padtruth{i:02}"]=Task("mx_separate.py",("pad",2*i))
        if i<4:
            for task in TASKS:
                jobs[f"step_{task}_{i}"]=Task("mx_separate.py",("time",task,i))
    jobs["aggregate"]=Task("mx_separate.py",("score",),tuple(jobs))
    return jobs

def inputs(task,i):
    root=verify(DIR/"wave"/f"{task}_{i//2:02}")
    with (root/f"p{i}.csv").open() as fp:return list(csv.DictReader(fp))

class ExactSpring(Pad):
    """Correct the model in the observation branch only. Keep inverse and integral gains."""
    def __init__(self,g,target,stiff,W):
        super().__init__(g,"update",target,True,true_load=W)
        self.actual=stiff
    def act(self,t,q,amps,seen):
        d=self.g.p0[2]-self.g.terms(q)[-1][2]
        return super().act(t,q,amps,self.actual*max(0.,d))

def pad(i):
    q,d,s=parent(3991211,i)
    g=Geometry(q);out=[]
    for mass,case,k,sensor in grid("pad"):
        tr=schedule("pad",q,d,mass,case,k,s)
        # Nominal/real k affect pressure estimates, not the control-point or desired inverse.
        current=tr.e[:,1].copy()
        for known in (False,True):
            if not known and sensor:continue
            variants=[]
            if not sensor:
                variants.append(("k",ExactSpring(g,tr.target[:,3],k,current if known else None)))
            if known:
                variants.append(("force" if sensor else "nominal",controller(tr,"update",sensor,oracle_W=True)))
            for variant,h in variants:
                a,data=record(tr,h,save_full=True)
                r=score(tr,a,data)
                out.append(dict(parent=i,case=case,k=k,mass=mass,method=variant,known=int(known),
                                **{t:r[t]for t in FIELDS}))
    return out

FIELDS=("press_N","peak_N","zero_ms","xy_mm","estimated_N","first_peak_N","clips",*BURDEN)

def step(task,i):
    q,d,s=parent(3991211,i)
    old=inputs(task,i)
    checks=[]
    for line in old:
        case=line["case"]
        if task=="brake":case=int(case)
        tr=schedule(task,q,d,float(line["mass"]),case,float(line["k"]),s)
        a,b=record(tr,controller(tr,line["policy"],line["mode"]=="sensor"),sub=4,save_full=True)
        new=score(tr,a,b)
        checks.append(dict(task=task,parent=i,index=line["index"],policy=line["policy"],case=case,
             **{k:abs(float(line[k])-new[k]) for k in ("press_N","peak_N","xyz_mm","speed","sat_ms","clips",
                    "all_I_peak_frac","all_T_peak_frac")}))
    return checks

def score_truth():
    rows=[];step_rows=[]
    for key in json.loads(os.environ["MX_DEPS"]):
        if key=="axischeck":continue
        with (dep(key)/"rows.csv").open() as f:
            (rows if key.startswith("padtruth") else step_rows).extend(csv.DictReader(f))
    rec={}
    for r in rows:
        key=int(r["parent"]),r["case"],float(r["k"]),float(r["mass"]),r["method"],int(r["known"])
        assert key not in rec
        rec[key]=np.array([r[k] for k in FIELDS],float)
    for i in range(32):
        for r in inputs("pad",i):
            if r["policy"] not in ("feedback","update"):continue
            m="nominal" if r["mode"]=="joint" else "force"
            if r["policy"]=="feedback":m+="fb"
            key=i,r["case"],float(r["k"]),float(r["mass"]),m,0
            assert key not in rec
            rec[key]=np.array([r[k] for k in FIELDS],float)
    out=[]
    def stack(case,k,method,known):
        return np.array([[rec[i,case,k,m,method,known]for m in (.2,.4,.6)]for i in range(32)])
    for case,k in it.product(("carry","handover"),(600.,900.,1200.)):
        f=stack(case,k,"nominalfb",0)
        for method in ("nominalfb","forcefb","nominal","k","force"):
            for known in ([0] if method.endswith("fb") else [0,1]):
                x=stack(case,k,method,known)
                if k==900. and method=="k":
                    np.testing.assert_array_equal(x,stack(case,k,"nominal",known))
                row=x.mean((0,1))
                out.append(dict(case=case,k=k,method=method,actual_load=known,n=32,
                    **dict(zip(FIELDS[:7],row[:7])),lower_than_joint_fb=(x[:,:,0].mean(1)<f[:,:,0].mean(1)).sum(),
                    worst_N=x[:,:,1].max(),burden_gt5_vs_joint_fb=np.mean(np.any(x[:,:,7:]>f[:,:,7:]*1.05+1e-7,2))))
    check=[]
    for t in TASKS:
        r=[z for z in step_rows if z["task"]==t]
        summary={f:max(float(v[f])for v in r)for f in list(r[0])[5:]}
        check.append(dict(task=t,count=len(r),**summary))
    path=Path(os.environ["MX_OUT"])
    export(path/"pad_factor.csv",out)
    export(path/"timing.csv",check)
    export(path/"timing_rows.csv",step_rows)
    result(dict(additional=len(rows),unique_cells=len(rec),refined=len(step_rows),
                axes=json.loads((dep("axischeck")/"result.json").read_text())))

if __name__=="__main__":
    if sys.argv[1]=="score":score_truth()
    elif sys.argv[1]=="axis":
        # Identical draws for the two step sizes.
        a,b=collect(256,3991300,40),collect(256,3991300,80)
        result(dict(n=256,maximum=[float(np.max(abs(x-y))) for x,y in zip(a,b)],
                    different_suffix=int(np.sum(a[1].argmin(-1)!=b[1].argmin(-1)))))
    else:
        if sys.argv[1]=="time":rows=step(sys.argv[2],int(sys.argv[3]))
        else:
            i=int(sys.argv[2]);rows=pad(i)+pad(i+1)
        export(Path(os.environ["MX_OUT"])/"rows.csv",rows)
        result(dict(rows=len(rows)))
