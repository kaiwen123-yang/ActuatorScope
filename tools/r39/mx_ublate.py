"""No early posture change in this second bank. No trajectory outcome enters candidate generation. Preserve selection and genuine rejection provenance."""
from mx_uawire import *
from ub_roll import record,candidates,observer,act,virtual,compressed,rms
from dx_contactctl import evaluate_contact
TYPES=("old","selected","denied","other_pass","short","reverse")
BFILES=F+("ub_roll.py","mx_ublate.py","vd_plan.py","vd_world.py","dx_contactctl.py",TOP/"experiments/r39/ub_protocol.md",DIR/"uawire/summary/done.json")
def create(loc,b,views=3,reps=2):
    r,i=loc;m,w,nets=b;s=sw_sample(r,i)
    with np.load(verify(DIR/"vdmain"/tag(r,i))/"live.npz")as f:data=dict(f)
    rows=[];meta=[];gap=0.;match=0.
    for h in range(views):
        for rep in range(reps):
            env=init_world(s,r,i,2,rep)
            try:
                issued=data["wire"][h,rep*2,3,:33];old=data["z"][h,rep*2,3,33:]
                a=controller(s,m,w[h][0],geometry=False)
                packets=[];logs=[];x=[]
                for k,u in enumerate(issued):
                    y=env.sensed(k);packets.append(y.copy())
                    if not k:a.start_step(y,s[0]["d"]["m0"],s[3])
                    a.ctrl.pi.committed=u.copy();a.step(k,y)
                    x.append(sense(a,k,y,u));logs.append(env.advance(k,u))
                obs=np.stack(x);np.testing.assert_array_equal(obs[:,53],data["estimate"][h,rep*2,2,:33])
                W,past,v=record(a,x,nets["paired"],old)
                target,menu,count=candidates(a.geom,W,past,old)
                match=max(match,float(abs(target-data["z"][h,rep*2,2,33:]).max()))
                meta.append(count)
                st=env.o.state();prefix=np.vstack(logs);goal=a.ref["request"]
                for label,z,reason in menu:
                    make=lambda:observer(s,m,w[h][0],packets,issued)
                    # Both predictors finish before opening this branch of the simulator.
                    q=[simulate(mdl,z,trace=True)for mdl in W]
                    pred=np.stack([cost(t,past)[0][:30]for t in q])
                    usim=np.stack([t["history"][::50,6:12]for t in q])
                    uv,p=virtual(make(),v,z);high=compressed(p,goal,past)
                    env.o.restore(st)
                    u,y=act(make(),z,lambda j:env.sensed(j+33),lambda j,t:env.advance(j+33,t))
                    observed=np.vstack((prefix,y));truth=actual(observed,goal)
                    if label in ("old","selected"):
                        idx=2+int(label=="old")
                        gap=max(gap,float(abs(u-data["wire"][h,rep*2,idx,33:]).max()),
                            float(abs(observed[::50,50]-data["truth"][h,rep*2,idx]).max()))
                    rows.append(dict(h=h,rep=rep,role=TYPES.index(label),reason=reason,cmd=z,
                        pred=pred,high=high,usim=usim,uv=uv,wire=u,true=truth,
                        stored=np.mean(prefix[:,np.r_[24:30,32:38]]**2,0),
                        peak0=np.r_[prefix[:,57].max(),prefix[:,59:71].max(0)],
                        raw=obs[-1],state=v))
            finally:env.reset_parameters()
    plant.robot.cache_clear()
    assert gap<1.e-7 and match<1.e-9,(gap,match)
    d=packseq(rows);assert all(np.isfinite(x).all()for x in d.values())
    return d,dict(n=len(rows),calls=np.sum(meta,0).tolist(),gap=gap,match=match)
def plan():
    q={tag(r,i):Task("mx_ublate.py",(r,i),files=BFILES+(DIR/"vdmain"/tag(r,i)/"done.json",))for r,i in POP}
    q["summary"]=Task("mx_ublate.py",("summary",),tuple(q));return q
def pairs(p):
    with np.load(p/"pairs.npz")as f:d=dict(f)
    ix=np.where(d["role"]==0)[0];assert len(ix)==6
    left=np.repeat(ix,np.diff(np.r_[ix,len(d["role"])]))
    assert np.array_equal(d["rep"],d["rep"][left]) and np.array_equal(d["h"],d["h"][left])
    return d,left
def summarize(out):
    info=[];summary=[];slots=[]
    for j,(r,i) in enumerate(POP):
        p=dep(tag(r,i));d,old=pairs(p);b=json.loads((p/"result.json").read_text());info.append(b)
        for k,role in enumerate(d["role"]):
            ref=old[k];truth=d["true"][k]-d["true"][ref]
            for name,F,U in (("surrogate",d["pred"].mean(1),d["usim"].mean(1)),("native",d["high"],d["uv"])):
                pred=F[k]-F[ref];y=d["wire"];err=U-y
                slots.append(dict(root=r,parent=i,h=int(d["h"][k]),rep=int(d["rep"][k]),role=TYPES[role],why=int(d["reason"][k]),model=name,
                    true=bool(truth[6:].max()>1.e-7),pred=bool(pred[6:].max()>1.e-7),
                    high=bool((truth[6:]>.05*d["true"][ref,6:]+1.e-7).any()),
                    abs_umrad=rms(err[k])*1.e6,diff_umrad=rms(err[k]-err[ref])*1.e6,force_mN=abs(pred[:2]-truth[:2]).mean()*1000.,
                    I_mA=abs(pred-truth)[np.r_[6:12,18:24]].mean()*1000.,T_mNm=abs(pred-truth)[np.r_[12:18,24:30]].mean()*1000.))
    for label in ("all","known","novel"):
        for typ in TYPES:
            for model in ("surrogate","native"):
                q=[a for a in slots if a["role"]==typ and a["model"]==model and(label=="all"or(a["parent"]%4>=2)==(label=="novel"))]
                if not q:continue
                summary.append(dict(group=label,role=typ,version=model,n=len(q),parents=len({(a["root"],a["parent"])for a in q}),
                   increased=sum(int(a["true"])for a in q),alarm=sum(int(a["pred"])for a in q),miss=sum(int(a["true"]and not a["pred"])for a in q),
                   false=sum(int(a["pred"]and not a["true"])for a in q),high=sum(int(a["high"])for a in q),
                   **{k:np.mean([a[k]for a in q])for k in ("abs_umrad","diff_umrad","force_mN","I_mA","T_mNm")}))
    export(out/"summary.csv",summary)
    result(dict(n=len(POP),cases=len(slots)//2,search=np.sum([v["calls"]for v in info],0).tolist(),gap=max(t["gap"]for t in info),match=max(t["match"]for t in info)))
if __name__=="__main__":
    out=Path(os.environ["MX_OUT"])
    if sys.argv[1]=="summary":summarize(out)
    else:
        d,b=create(tuple(map(int,sys.argv[1:])),bank());np.savez(out/"pairs.npz",**d);result(b)
