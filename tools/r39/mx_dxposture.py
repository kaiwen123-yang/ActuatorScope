"""Correction study: independent feedback clipping, direction gain, and available posture changes."""
import json
from dx_posture import *
ROOT_P=4019301
NPATH=240
NBL=3
LOW=(.13,.13,.23,0.)
HIGH=(.58,.13,.23,0.)
CONTROLS=("unchanged","clip65","lateral","geometry","free","authority","project","far","center",
           "physical13","neural13","physical_plus","neural_plus","exit_plus")
def bank_poses(d):
    h=d["policy"]
    previous=family_poses(h)
    seeds,fit=options(d)
    clean=[(q,0.,d["demand"])for q in previous]
    variants=["free","authority","project","far","center"]
    clean.extend([seeds[k]for k in variants])
    return clean,len(previous),int(equilibrium(h,previous).argmin()),fit

def latent_condition(d,z,j,stiffness):
    h=d["policy"];g=h.geo
    obj=ResponseArm(g.q0,z,j,True)
    obj.step(np.repeat(d["base"],50,0),env_for(0,len(d["base"])*50))
    e=tether_env(d["ref"],h.axis,h.center,g,stiffness,10.,"normal")
    obj.step(np.repeat(d["issued"],50,0),e[:ACH+50])
    h.restore(d["state"])
    for t in range(ACH+50,EARLIEST,50):
        u,_,_=h.step(obj.x[OBS],t,h.q)
        obj.step(u,e[t:t+50])
    result0=dict(initial=obj.state(),policy=h.snapshot(),actual=obj,env=e,noise=None)
    h.restore(d["state"])
    return result0

def predicted(d,world,poses,paths):
    records=[render(d,world,p,HIGH,2,path)for p,path in zip(poses,paths)]
    return {k:np.concatenate([r[k]for r in records],0)for k in records[0]}

def choose_estimate(values,demand,limit,guard=False):
    first=lambda key:np.stack([v[key][:limit,0]for v in values])
    ratio=first("load")
    if ratio[:,0].max()<LEVEL:return 0
    force=first("tension")
    location=first("point_mm")
    keep=(force>=force[:,:1]-.2)&(location<=np.maximum(5.,location[:,:1]+1.))
    keep&=(first("out_of_range")==0)
    quality=(ratio+.12*first("request")+.0003*first("saturated")+.006*location+
         1.2*np.maximum(0.,.95-force/demand)+.13*np.abs(force/demand-1.))
    if guard:
        exits=np.stack([v["early_speed"][:limit]for v in values])
        closure=np.stack([v["error_end_mm"][:limit]for v in values])
        keep&=(exits<=exits[:,:1]+.10).all(-1)
        keep&=(closure<=np.maximum(5.,closure[:,:1])).all(-1)
        quality+=.06*exits.max(-1)
    gain=np.min(quality[:,:1]-quality,0)
    q=int(np.argmax(np.where(keep.all(0),gain,0.)))
    return q if gain[q]>.005 else 0

def lock(first,out):
    W=load_hard(verify(DIR/"dxshift/weights"))["paired_40401"]
    n=0
    for i in range(first,first+NBL):
        d,priv,meta=condition(ROOT_P,i)
        poses,base,idx,fit=bank_poses(d)
        h=d["policy"]
        paths=[path_for(h,v[0],v[1])for v in poses]
        assert all(p is not None for p in paths)
        models=descriptions(d,W)[1:];k=estimate_stiffness(d)
        a,b=[predicted(d,latent_condition(d,z,j,k),poses,paths)for z,j in models]
        sel=lambda v,n:choose_estimate([v],d["demand"],n)
        ids=[0,0,0,idx,*range(base,len(poses)),sel(a,base),sel(b,base),sel(a,len(poses)),sel(b,len(poses)),
             choose_estimate([a,b],d["demand"],len(poses),True)]
        assert len(ids)==len(CONTROLS)
        save(out/f"lock{i}.npz",poses=np.stack([np.r_[*p]for p in poses]),count=base,
             assignment=np.array(ids),fit=fit,k_est=k,nominal=d["demand"])
        n+=len(poses);plant.robot.cache_clear()
        print(i,idx,ids[-5:],flush=True)
    result(dict(first=first,poses=n))

def test(first,out):
    folder=dep(f"l{first}")
    for i in range(first,first+NBL):
        d,t,meta=condition(ROOT_P,i)
        x=dict(np.load(folder/f"lock{i}.npz"))
        poses=[(a[:6],a[6],a[7])for a in x["poses"]]
        assert abs(float(x["nominal"])-d["demand"])<1.e-12
        paths=[path_for(d["policy"],q,b)for q,b,w in poses]
        assert all(v is not None for v in paths)
        rows=[]
        for sub in (2,4):
            alternatives0=[render(d,t,p,HIGH,sub,path)for p,path in zip(poses,paths)]
            raw0=baseline(d,t,sub);clip0=render(d,t,poses[0],LOW,sub,paths[0])
            active=alternatives0+[raw0,clip0]
            metrics={k:np.concatenate([v[k]for v in active])for k in active[0]}
            rows.append(metrics)
        values=pack(rows)
        chosen=x["assignment"].copy()
        chosen[:2]=[len(poses),len(poses)+1]
        save(out/f"actual{i}.npz",**values,choice=chosen,limit=x["count"],demand=d["demand"],
             success=x["fit"],k=x["k_est"],stiff=t["env"][0,3])
        plant.robot.cache_clear()
        print(i,len(poses),flush=True)
    result(dict(first=first,n=NBL))

def finish(out):
    rows=[];pairs=[];coverage=[];allstats=[]
    for i in range(NPATH):
        f=dep(f"r{i//NBL*NBL}")
        y=dict(np.load(f/f"actual{i}.npz"));ix=y["choice"];limit=int(y["limit"])
        m=examine(y)
        before=y["load"][:,0,0]
        # Reference of all relief comparisons is the corrected fixed pose (lateral feedback).
        state={k:v[ix]for k,v in m.items()}
        state["command"]=ix
        state["tight"]=state["with_release"]&(np.abs(y["tension"][:,ix,0]/float(y["demand"])-1.)<=.1).all(0)
        state["clear"]=(y["load"][:,ix,0]<LEVEL).all(0)
        state["risk"]=(before>=LEVEL).all()
        state["range"]=float(y["demand"])>28.
        state["forces"]=float(y["demand"])
        state["fit"]=y["success"]
        state["any_prior"]=bool(m["controlled"][:limit].any())
        state["any_new"]=bool(m["controlled"][:-2].any())
        state["exit_prior"]=bool(m["with_release"][:limit].any())
        state["exit_new"]=bool(m["with_release"][:-2].any())
        allstats.append(state)
    x=pack(allstats)
    for name,q in (("all",np.ones(NPATH,bool)),("above28",x["range"]),("up_to28",~x["range"]),("risk",x["risk"])):
        for j,method in enumerate(CONTROLS):
            data={k:int(v[q,j].sum())for k,v in x.items()if v.ndim==2 and v.shape[1]==len(CONTROLS)and v.dtype.kind=="b"}
            means={k:float(v[q,j].mean())for k,v in x.items()if v.ndim==2 and v.shape[1]==len(CONTROLS)and v.dtype.kind=="f"}
            rows.append(dict(group=name,method=method,n=int(q.sum()),**data,**means))
        coverage.append(dict(group=name,n=int(q.sum()),**{k:int(x[k][q].sum())for k in ("any_prior","any_new","exit_prior","exit_new")}))
    tests=(("clip65","unchanged"),("lateral","clip65"),("project","geometry"),("authority","geometry"),
           ("neural_plus","neural13"),("physical_plus","physical13"),("neural_plus","physical_plus"),("exit_plus","neural_plus"))
    columns=("with_release","controlled","peak","position","force_error","snap_speed","tight")
    for a,b in tests:
        for k in columns:
            t=x[k][:,CONTROLS.index(a)].astype(float)-x[k][:,CONTROLS.index(b)]
            h=student.ppf(1.-.025/(len(tests)*len(columns)),len(t)-1)*t.std(ddof=1)/np.sqrt(len(t))
            pairs.append(dict(method=a,base=b,metric=k,n=len(t),difference=t.mean(),lo=t.mean()-h,hi=t.mean()+h))
    export(out/"measures.csv",rows);export(out/"opportunity.csv",coverage);export(out/"pairs.csv",pairs)
    result(dict(seed=ROOT_P,n=NPATH,methods=CONTROLS,fit_success=x["fit"].sum(0).tolist(),
           comparisons=len(pairs),ref="lateral",new_menu=5))

def plan():
    verify_graph("dxdirection",True)
    files=POST_FILES+(DIR/"dxdirection/summary/done.json",)
    jobs={}
    for i in range(0,NPATH,NBL):
        jobs[f"l{i}"]=Task("mx_dxposture.py",("lock",i),files=files)
        jobs[f"r{i}"]=Task("mx_dxposture.py",("test",i),(f"l{i}",))
    jobs["summary"]=Task("mx_dxposture.py",("summary",),tuple(jobs))
    return jobs
if __name__=="__main__":
    tag=sys.argv[1];out=Path(os.environ["MX_OUT"])
    if tag=="summary":finish(out)
    else:{"lock":lock,"test":test}[tag](int(sys.argv[2]),out)
