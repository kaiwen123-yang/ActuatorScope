"""Generate causal pairs and within-packet action labels. No hardware I/O."""
from dx_duet import *
DATA_D={"train":(4018511,4096,16),"tune":(4018512,256,16),"test":(4018513,256,8)}
X_D=("x","prior","static","signal","tare","split","aux","act","forecast")
Y_D=("state","theta","response","amp","clip")
D_SIGNED=DUO_FILES+("mx_dxservotune.py",DIR/"dxbalfix/summary/done.json")

def parts_d(split):
    seed,n,b=DATA_D[split]
    return [split+str(i)for i in range(0,n,b)]

def verify_model(first,out):
    seed=4018492
    gap=[];same=[];step=[]
    for i in range(first,first+4):
        p=sample_setup(seed,i,"test")
        tr=trial(seed,i,p["program"],p["surface"])
        z,j=calibrate(tr)
        kind=CASES_D[i%len(CASES_D)]
        c=perturbation(tr,seed,i,kind,"test")
        a,b=emit_course(tr,z,j,c,p["settings"])
        x,y=emit_course(tr,z,j,c,p["settings"],False)
        for k in a:np.testing.assert_array_equal(a[k],x[k])
        for k in b:
            if k=="response":np.testing.assert_array_equal(b[k][:,0],y[k][:,0])
            else:np.testing.assert_array_equal(b[k],y[k])
        u,v=emit_course(tr,z,j,c,p["settings"],True,4)
        gap.append(float(rms(v["state"][:,0]-b["state"][:,0])))
        # Simultaneous command response. Changing measurements or parameters after k
        # cannot change the current legal observation, even for a drive change after this packet.
        change={k:t.copy()if isinstance(t,np.ndarray)else t for k,t in c.items()}
        change["kp"][31:]*=.88;change["meter"][32:]*=1.04
        changed,actual=emit_course(tr,z,j,change,p["settings"],False)
        for k in a:np.testing.assert_array_equal(a[k][:32],changed[k][:32])
        step.append(float(abs(actual["state"][32:,0]-b["state"][32:,0]).max()))
        # The new innovation features must not change the basic observer history.
        base=Observer(permitted(tr),z,j);ctl=Delayed(permitted(tr),z,j,"static",None,p["settings"])
        w=World(tr,c)
        try:
            errors=[]
            for k in range(LEN_D):
                packet=w.sensed(k)
                v=base.read(k,packet,ctl.last,ctl.integral)
                u,_,_=ctl.act(k,packet)
                errors.append(max(abs(v["base"][:14]-a["prior"][k]).max(),
                              abs(v["mechanics"][3]-a["static"][k,0])))
                w.advance(k,u)
        finally:w.reset_parameters()
        same.append(max(errors));assert same[-1]<1.e-10
        plant.robot.cache_clear()
    result(dict(first=first,n=4,force_gap=gap,step_effect=step,parity=max(same),solve=normal_check()))

def generate(split,first,out):
    seed,n,block=DATA_D[split]
    x=[];y=[];meta=[]
    for i in range(first,first+block):
        f,v,h=build_courses(seed,i,split)
        x.append(f);y.append(v);meta.append(h)
        print(i,flush=True)
    x=pack(x);y=pack(y);meta=np.stack(meta)
    assert tuple(x)==X_D and tuple(y)==Y_D
    assert all(np.isfinite(a).all()for a in (*x.values(),*y.values()))
    save(out/"legal.npz",**{k:v.astype("f")for k,v in x.items()})
    save(out/"labels.npz",**{k:v.astype("f")for k,v in y.items()},meta=meta)
    result(dict(seed=seed,split=split,first=first,n=block,cases=np.bincount(meta[...,0].ravel(),minlength=len(CASES_D)).tolist(),
        sessions=int(np.prod(meta.shape[:2])),peak=float(y["response"][...,2].max()),
        clipped=int(y["clip"].sum()),rows=int(y["clip"].size)))

def finish(out):
    audit=[json.loads((dep(f"verify{i}")/"result.json").read_text())for i in range(0,32,4)]
    density=np.concatenate([v["force_gap"]for v in audit])
    effect=np.concatenate([v["step_effect"]for v in audit])
    jobs={}
    for split,(seed,n,b)in DATA_D.items():
        values=[json.loads((dep(k)/"result.json").read_text())for k in parts_d(split)]
        count=np.sum([q["cases"]for q in values],axis=0)
        assert int(sum(q["n"]for q in values))==n
        assert count[0]==n and int(sum(count))==n*(len(CASES_D)if split=="test"else 2)
        jobs[split]=dict(seed=seed,n=n,counts=dict(zip(CASES_D,count.tolist())),sessions=int(sum(count)),
                      peak=max(q["peak"]for q in values),clipped=sum(q["clipped"]for q in values),
                      packets=sum(q["rows"]for q in values),interventions=sum(q["rows"]for q in values)*3)
    result(dict(folds=jobs,packets=X_D,labels=Y_D,arms=BIAS_D.tolist(),
        parity=max(v["parity"]for v in audit),solve=max(v["solve"]for v in audit),
        tests=len(density),density_p95=float(np.quantile(density,.95)),density_max=float(max(density)),
        future_changes=int((effect>1.e-4).sum())))

def plan():
    verify_graph("dxbalfix",True)
    jobs={f"verify{i}":Task("mx_dxduet.py",("audit",i),files=D_SIGNED)for i in range(0,32,4)}
    tests=tuple(jobs)
    for split,(seed,n,b)in DATA_D.items():
        for i in range(0,n,b):
            jobs[split+str(i)]=Task("mx_dxduet.py",(split,i),tests)
    jobs["summary"]=Task("mx_dxduet.py",("summary",),tuple(jobs))
    return jobs
if __name__=="__main__":
    k=sys.argv[1];out=Path(os.environ["MX_OUT"])
    if k=="summary":finish(out)
    elif k=="audit":verify_model(int(sys.argv[2]),out)
    else:generate(k,int(sys.argv[2]),out)
