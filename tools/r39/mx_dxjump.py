"""Unannounced change in proportional gain. Calibrate prompt first, then test opening and repair separately."""
import json
from dx_jump import *
J_TRAIN=4015401
J_TEST=4015403
J_N=96
J_BLOCK=3
PRIM=("stable_only","drop_conservative","both_signs")
LATE=("fixed","cancel","recompute")
CHANGES=("unchanged","early_drop","early_rise","too_late")
NAMES=tuple(f"{q}_{k}"for q in PRIM for k in LATE)

def attributes(i):
    # Initial program is balanced, not passed to any solver. Opposite preparations within each stratum.
    return ("memory","play")[i%2],(i//2)%2

def setting(seed,i):
    r=np.random.default_rng([seed,i,555])
    t=int(r.integers(810,946))
    low=r.uniform(.70,.89);high=r.uniform(1.11,1.26)
    return np.array([(2401,1.),(t,low),(t,high),(int(r.integers(1040,1171)),low)])

def altered(context,env):
    d,sim,s,past,e,eta=context
    v=e.copy()
    v[max(0,int(env[0])-CUT):,14]=env[1]
    return d,sim,s,past,v,eta

def information_models(d,W):
    geo=Geometry(d["q"]);co=compile_geo(d)
    pair=filter_bank(d,co,geo)
    hard=filter_bank(d,co,geo,True)
    z,j=decide(encode(d,pair),"paired",W)
    a,k=decide(compact(hard),"hard")
    models=((z,j,False),(a,k,True))
    specs=[history_state(d,geo,co,*r)for r in models]
    # Select the lower pre-cut sensor replay error before receiving an intervention.
    def residual(t):
        p=t[0]
        a=forecast_native(p,co[:P],schedule_open(d["u"][:P]),P)
        return np.mean(((d["obs"][1:]-a["obs"])/TOL)**2)
    chosen=int(np.argmin([residual(t)for t in specs]))
    return specs,chosen,co,models

def first_action(d,W):
    specs,k,co,params0=information_models(d,W)
    sets=[[world_jump(d,co,w,scenario)for w in specs]for scenario in FAMILY1]
    opts=[decide_joint(d,co,sum(sets[:m],[]))for m in (1,3,4)]
    return dict(arms=np.stack([q[0]for q in opts]),margins=np.array([q[1]for q in opts]),
                chosen=np.asarray(k),z=params0[k][0],mode=np.asarray(params0[k][1]),hard=np.asarray(params0[k][2]))

def write_policy(arg,first,out):
    W=nets(verify(DIR/"dxguard2/weights"))["paired"]
    seed=J_TRAIN if arg=="cal"else J_TEST
    rows=[]
    for i in range(first,first+J_BLOCK):
        f,probe=attributes(i)
        d,*_=prefix9(seed,i,f,probe)
        rows.append(first_action(d,W))
        plant.robot.cache_clear()
    save(out/"locked.npz",**pack(rows))
    result(dict(root=seed,first=first,n=J_BLOCK,plans=PRIM))

def observations(seed,i,info,cal=False,threshold=None):
    f,probe=attributes(i)
    ctx=prefix9(seed,i,f,probe);d=ctx[0]
    geo=Geometry(d["q"]);co=compile_geo(d)
    spec=history_state(d,geo,co,info["z"],int(info["mode"]),bool(info["hard"]))
    eta=noise(seed,i)[P+1:P+SEEN+1,6:]
    outcomes=[]
    for law in setting(seed,i)[:1 if cal else len(CHANGES)]:
        # The environment is used only to gather the already realized feedback.
        env=altered(ctx,law)
        actions=[];els=[];profiles=[]
        for u in info["arms"]:
            tape,y=prefix_measure(env,u,eta)
            profile,score,curve=detect(co,spec,tape,y)
            if not cal and score>threshold:
                recomputed=repair(d,co,spec,profile,u,tape)
                cancel=u.copy();cancel[SEEN:]=0.
            else:cancel=u;recomputed=u
            actions.extend([u,cancel,recomputed])
            els.append(score);profiles.append(profile)
        outcomes.append(dict(actions=np.stack(actions),evidence=np.asarray(els),predicted=np.asarray(profiles)))
    x=pack(outcomes)
    if not cal:
        # Invisible switch cannot alter any earlier observations or chosen action suffix.
        for key in x:np.testing.assert_array_equal(x[key][0],x[key][3])
        blocks=x["actions"].reshape(len(CHANGES),len(PRIM),len(LATE),L,6)
        assert (blocks[:,:,:,:SEEN]==info["arms"][None,:,None,:SEEN]).all()
    return x

def score_branch(first,out,cal):
    prefix="cal"if cal else "test"
    seed=J_TRAIN if cal else J_TEST
    cutoff=None if cal else json.loads((dep("cut")/"result.json").read_text())["threshold"]
    with np.load(dep(f"{prefix}{first}")/"locked.npz")as v:raw=dict(v)
    reports=[]
    for j in range(J_BLOCK):
        reports.append(observations(seed,j+first,at(raw,j),cal,cutoff))
        plant.robot.cache_clear()
    r=pack(reports)
    for a in r.values():assert np.isfinite(a).all()
    save(out/"post.npz",**r)
    result(dict(first=first,seed=seed,n=J_BLOCK,calibration=cal))

def threshold(out):
    x=np.concatenate([np.load(dep(f"noise{i}")/"post.npz")["evidence"]for i in range(0,J_N,J_BLOCK)])
    # One maximum per no-event parent over all initial choices. Use a fixed rank in this synthetic group.
    v=x.max((1,2));rank=int(np.ceil(.95*(J_N+1)))
    gate=float(np.sort(v)[rank-1])
    result(dict(seed=J_TRAIN,n=len(v),rank=rank,threshold=gate,over=int(sum(v>gate))))

def execute(first,out):
    a=np.load(dep(f"read{first}")/"post.npz")["actions"]
    rows=[]
    for i in range(first,first+J_BLOCK):
        f,probe=attributes(i)
        ctx=prefix9(J_TEST,i,f,probe)
        for k,v in enumerate(setting(J_TEST,i)):
            world=altered(ctx,v)
            data=response_views(*world,np.concatenate([EMPTY[None],a[i-first,k]]))
            fixed=data[:,1:,0].reshape(2,3,3,25)
            assert np.all(fixed==fixed[:,:,:1])
            rows.append(data)
        plant.robot.cache_clear()
    scores0=np.stack(rows).reshape(J_BLOCK,len(CHANGES),2,len(NAMES)+1,4,25)
    save(out/"real.npz",values=scores0)
    result(dict(n=J_BLOCK,first=first))

def summary(out):
    collect=lambda arg,file,key:np.concatenate([np.load(dep(f"{arg}{i}")/(file+".npz"))[key]for i in range(0,J_N,J_BLOCK)])
    v=collect("actual","real","values")
    r=collect("read","post","evidence")
    p=collect("read","post","predicted")
    cut=json.loads((dep("cut")/"result.json").read_text())
    actions=collect("read","post","actions")
    vals=actions.reshape(J_N,4,3,3,L,6)
    detected=r>cut["threshold"]
    labels=np.stack([setting(J_TEST,i)for i in range(J_N)])
    rows=[]
    for j,g in enumerate(CHANGES):
        for i,k in enumerate(PRIM):
            seen=detected[:,j,i]
            q=p[:,j,i,1]
            y=labels[:,j,1]
            equal=(np.sign(y-1.)==np.sign(q-1.))&seen
            changes=(vals[:,j,i,0]!=vals[:,j,i,2]).any((1,2))
            base=v[:,j,:,1+i*3]
            modified=v[:,j,:,3+i*3]
            ref=v[:,j,:,0]
            valid0=admissible(base-ref).all(1)
            valid1=admissible(modified-ref).all(1)
            rows.append(dict(law=g,plan=k,n=J_N,fired=int(seen.sum()),right_sign=int(equal.sum()),
                      gain_error_if_observed=float(abs(y[seen]-q[seen]).mean())if seen.any()and j in (1,2)else "",
                      changed=int(changes.sum()),rescued=int(sum(valid1&~valid0)),lost=int(sum(valid0&~valid1)),
                      early_failed=int(sum(~admissible((base-ref)[:,:,[0]]).all(1)))))
    export(out/"events.csv",rows)
    export(out/"controls.csv",scores(v,NAMES,CHANGES))
    result(dict(calibration=cut,seed=J_TEST,n=J_N,events=CHANGES,programs=("memory","play"),guard=FAMILY1,
                evidence_at=OBS_END,first_new=OBS_END+50,policies=NAMES))

def check(i):
    ctx=prefix9(4015399,i,"memory",i%2)
    d=ctx[0];geo=Geometry(d["q"]);co=compile_geo(d)
    z0,j=decide(compact(filter_bank(d,co,geo)),"smooth")
    s=history_state(d,geo,co,z0,j,False)
    B=basis("hinge")
    y=response_jump(d,co,s,STABLE,B=B)
    a=forecast_native(s[0],co[P:],next_law(d),1,48,s[1],d["xyz"],B)
    for k in ("score","J","region"):np.testing.assert_allclose(y[k],a[k],atol=1e-9,rtol=1e-10)
    y=response_jump(d,co,s,FAMILY1[1],B=B)
    u=np.random.default_rng([4015399,i]).uniform(-1.,1.,(8,6))
    eps=1.e-7
    f=lambda a:response_jump(d,co,s,FAMILY1[1],B@u*a)["score"]
    ref=(f(eps)-f(-eps))/(2*eps)
    return float(np.linalg.norm(ref-y["J"]@u.ravel())/np.linalg.norm(ref))

def plan():
    verify_graph("dxguard2",True)
    jobs={f"gate{i}":Task("mx_dxjump.py",("gate",i),files=JFILES)for i in range(4)}
    tests=tuple(jobs)
    for i in range(0,J_N,J_BLOCK):
        jobs[f"cal{i}"]=Task("mx_dxjump.py",("cal",i),tests)
        jobs[f"noise{i}"]=Task("mx_dxjump.py",("noise",i),(f"cal{i}",))
    jobs["cut"]=Task("mx_dxjump.py",("cut",),tuple(f"noise{i}"for i in range(0,J_N,J_BLOCK)))
    for i in range(0,J_N,J_BLOCK):
        jobs[f"test{i}"]=Task("mx_dxjump.py",("test",i),tests)
        jobs[f"read{i}"]=Task("mx_dxjump.py",("read",i),(f"test{i}","cut"))
        jobs[f"actual{i}"]=Task("mx_dxjump.py",("actual",i),(f"read{i}",))
    jobs["summary"]=Task("mx_dxjump.py",("summary",),tuple(jobs))
    return jobs

if __name__=="__main__":
    k=sys.argv[1];out=Path(os.environ["MX_OUT"])
    i=int(sys.argv[2])if len(sys.argv)>2 else None
    if k=="gate":result(dict(i=i,error=check(i)))
    elif k in ("cal","test"):write_policy(k,i,out)
    elif k=="noise":score_branch(i,out,True)
    elif k=="cut":threshold(out)
    elif k=="read":score_branch(i,out,False)
    elif k=="actual":execute(i,out)
    elif k=="summary":summary(out)
    else:raise ValueError(k)
