"""Do not infer axis localization from a sweep where a single axis dominates."""
import json
from dx_direction import *
N_DIR=5*N_AX
B_DIR=3

def lock_dir(first,out):
    W=load_hard(verify(DIR/"dxshift/weights"))["paired_40401"]
    records=[]
    for i in range(first,first+B_DIR):
        d,t,m=condition(DIR_SEED,i)
        v=choose_all(d,W)
        # Causal current + predicted change from desired tension; a simple projection comparator.
        h=d["policy"];y=d["history"][-1]
        b,j,p=h.terms(y[:6])
        raw=plant.KT*y[6:]-j*(d["demand"]-d["force"][-1])
        extrap=abs(raw)/plant.CAP
        peak=abs(plant.KT*d["history"][-1,6:])/plant.CAP
        stat=abs(b-j*d["demand"])/plant.CAP
        save(out/f"m{i}.npz",**v,instant=peak,extrap=extrap,reference=stat,**m)
        records.append(len(v["poses"]))
        print(i,m["axis_design"],len(v["poses"]),flush=True)
        plant.robot.cache_clear()
    result(dict(first=first,counts=records))

def release_dir(first,out):
    folder=dep(f"a{first}");sizes=[]
    for i in range(first,first+B_DIR):
        d,t,m=condition(DIR_SEED,i)
        with np.load(folder/f"m{i}.npz")as a:
            positions=a["poses"];selected=a["chosen"]
            assert int(a["raw"])==m["raw"]
        np.testing.assert_array_equal(family_poses(d["policy"]),positions)
        responses=pack([enact(d,t,positions,sub)for sub in (2,4)])
        assert all(np.isfinite(v).all()for v in responses.values())
        save(out/f"real{i}.npz",**responses,selected=selected,pre=fixed_receipt(d,t),demand=d["demand"])
        sizes.append(len(positions))
        print(i,len(positions),flush=True)
        plant.robot.cache_clear()
    result(dict(first=first,packed=sum(sizes)))

def summarize_dir(out):
    items=[];acts=[];stats=[]
    for i in range(N_DIR):
        k=i//B_DIR*B_DIR
        f=dict(np.load(dep(f"a{k}")/f"m{i}.npz"))
        y=dict(np.load(dep(f"b{k}")/f"real{i}.npz"))
        forecast=np.vstack((f["instant"],f["reference"],f["extrap"],f["prepeak"][:,0,0]))
        gt=y["prepeak"][:,0,0]
        # Primary prediction target remains the fixed-pose actual continuation.
        clean=y["pre"][:2].max()<LEVEL
        confirmed=(gt.max(-1)>=LEVEL).all()
        below=(gt.max(-1)<LEVEL).all()
        eligible=confirmed and gt.argmax(1)[0]==gt.argmax(1)[1]
        median=float(y["onset"][:,0,0].mean()-ACH)
        items.append(dict(actual=gt.mean(0),pred=forecast,clean=clean,event=confirmed,none=below,
                          supported=eligible,lead=median,designed=i%5,calls=f["screens"],raw=f["raw"]))
        decision=examine(y)
        choice=y["selected"]
        acts.append(dict(**{k0:q[choice]for k0,q in decision.items()},changed=choice!=0,
                  cleared=(y["load"][:,choice,0]<LEVEL).all(0)))
        stats.append([len(f["poses"]),f["critical"],y["demand"],decision["controlled"].any(),
                      decision["with_release"].any(),(choice[4]!=choice[5])])
    v=pack(items);a=pack(acts);stats=np.asarray(stats)
    assert len(np.unique(v["raw"]))==N_DIR
    names=("latest_current","static","extrapolate","nominal","physical","neural")
    warnings=[];bench=[];dist=[];conf=[]
    obs=v["actual"].argmax(-1)
    for g,mask in (("all",np.ones(N_DIR,bool)),("clean",v["clean"]),("events",v["event"]&v["clean"])):
        event=v["event"]&mask;none=v["none"]&mask;known=v["supported"]&mask
        naive=int(max(sum(known&(obs==i))for i in range(6)))
        for j,model in enumerate(names):
            f=v["pred"][:,j]
            alarm=f.max(1)>=LEVEL
            correct=f.argmax(1)==obs
            tp=event&alarm
            warnings.append(dict(group=g,method=model,n=int(mask.sum()),events=int(sum(event)),below=int(sum(none)),
              hit=int(sum(tp)),miss=int(sum(event&~alarm)),false=int(sum(none&alarm)),axis_cases=int(sum(known)),
              axis_correct=int(sum(known&correct)),alarm_and_axis=int(sum(known&correct&alarm)),best_constant=naive,
              median_lead_ms=float(np.median(v["lead"][tp]))if tp.any()else "",
              score_mae=float(abs(v["actual"][mask].max(1)-f[mask].max(1)).mean())))
            if g=="clean":
                for o in range(6):
                    for p in range(6):
                        conf.append(dict(method=model,axis=o+1,pred=p+1,
                                   n=int(sum(known&(obs==o)&(f.argmax(1)==p)))))
        for x in range(6):
            dist.append(dict(group=g,axis=x+1,designed=int(sum(mask&(v["designed"]==x))),
               realized=int(sum(mask&(obs==x))),known_events=int(sum(known&(obs==x)))))
        for j,k in enumerate(DECISIONS):
            q={key:int(sum(w[mask,j]))for key,w in a.items()if w.dtype.kind=="b"}
            q.update({key:float(w[mask,j].mean())for key,w in a.items()if w.dtype.kind!="b"})
            bench.append(dict(group=g,policy=k,n=int(mask.sum()),possible=int(sum(stats[mask,3])),
                 feasible_release=int(sum(stats[mask,4])),**q))
    export(out/"warnings.csv",warnings);export(out/"axis.csv",dist);export(out/"control.csv",bench)
    export(out/"confusion.csv",conf)
    result(dict(root=DIR_SEED,n=N_DIR,grid=GRID_N,cap_N=MAX_KNOWN,draws=int(sum(v["calls"])),
      distinct=len(np.unique(v["raw"])),max_screen=int(v["calls"].max()),programs=C_DRIVER,
      changed_neural_vs_physical=int(sum(stats[:,-1])),poses=int(sum(stats[:,0])),
      target_N=np.quantile(stats[:,2],[0.,.5,1.]).tolist(),prior_coverage=json.loads((dep("screen")/"result.json").read_text())))
def plan():
    verify_graph("dxtethercheck",True)
    jobs={"screen":Task("mx_dxdirection.py",("screen",),files=DFILES_T)}
    for i in range(0,N_DIR,B_DIR):
        jobs[f"a{i}"]=Task("mx_dxdirection.py",("seal",i),("screen",))
        jobs[f"b{i}"]=Task("mx_dxdirection.py",("release",i),(f"a{i}",))
    jobs["summary"]=Task("mx_dxdirection.py",("summary",),tuple(jobs))
    return jobs
if __name__=="__main__":
    stage=sys.argv[1];out=Path(os.environ["MX_OUT"])
    if stage=="screen":result(dict(seed=4019203,prior_only=768,available=test_distribution().tolist()))
    elif stage=="summary":summarize_dir(out)
    elif stage=="seal":lock_dir(int(sys.argv[2]),out)
    else:release_dir(int(sys.argv[2]),out)
