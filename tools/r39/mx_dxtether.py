"""Synthetic tether as one external-risk application. Freeze before comparing same-pose and switched arms."""
from dx_pullrisk import *
import json
from scipy.stats import t as student

T_ROOT=4019101
N_T=192
T_B=3
def pilot(i):
    d,t=preparation(4019100,i,C_DRIVER[i%4])
    h=d["policy"];poses=family_poses(h)
    # Only the selected timestamp and earlier inputs should be accessible to the forecaster.
    assert len(d["history"])==len(d["issued"])==ACH//50+1
    assert np.array_equal(h.last,d["issued"][-1])
    points=[]
    for q in poses:
        p,v=run_path(h,q)
        points.extend([np.linalg.norm(row[-1]-h.center)for row in v])
    assert max(points)<1.e-4
    y=enact(d,t,poses[:1],2)
    np.testing.assert_array_equal(y["prepeak"][:,0],y["prepeak"][:,1])
    return [len(poses),float(max(points)),float(t["history"][ACH,50])]

def seal(first,out):
    W=load_hard(verify(DIR/"dxshift/weights"))["paired_40401"]
    records=[]
    for i in range(first,first+T_B):
        d,sim=preparation(T_ROOT,i,C_DRIVER[i%4])
        start=time.perf_counter()
        v=choose_all(d,W)
        for a in v.values():assert np.isfinite(a).all()
        save(out/f"m{i}.npz",**v)
        records.append(dict(i=i,count=len(v["poses"]),seconds=time.perf_counter()-start))
        plant.robot.cache_clear()
        print(i,len(v["poses"]),flush=True)
    result(dict(data=records))

def actual_paths(first,out):
    folder=dep(f"seal{first}")
    sizes=[]
    for i in range(first,first+T_B):
        d,t=preparation(T_ROOT,i,C_DRIVER[i%4])
        with np.load(folder/f"m{i}.npz")as a:
            poses=a["poses"];selected=a["chosen"]
        np.testing.assert_array_equal(family_poses(d["policy"]),poses)
        repeats=[enact(d,t,poses,sub)for sub in (2,4)]
        measured=pack(repeats)
        for u in measured.values():assert np.isfinite(u).all()
        save(out/f"actual{i}.npz",**measured,selected=selected,pre=fixed_receipt(d,t),demand=d["demand"])
        sizes.append(len(poses));plant.robot.cache_clear()
        print(i,len(poses),flush=True)
    result(dict(sum_poses=int(sum(sizes))))

def examine(v):
    # [density, pose, nominal or sudden release]. The tension window ends before either type of release.
    def x(k):return v[k][:,:,0]
    risk=x("load");tension=x("tension")
    delta=risk[:,:1]-risk
    hold=(tension>=.90*v["demand"])&(tension>=tension[:,:1]-.20)&(x("sustained")>=.9)
    point=(x("point_mm")<=5.)&(x("point_mm")<=x("point_mm")[:,:1]+1.)
    joint=(v["out_of_range"]==0).all(2)
    exit0=((v["early_speed"]<=v["early_speed"][:,:1]+.1)&(v["error_end_mm"]<=5.)).all(2)
    ok=(delta>=.02)&hold&point&joint
    reduced=(delta>=.02).all(0)
    strict=((v["effort"]<=v["effort"][:,:1]+1.e-7).all((2,3))&
            (x("force_rms")<x("force_rms")[:,:1]-1.e-7)&(x("point_mm")<=x("point_mm")[:,:1]+1.e-7))
    return dict(load_relief=reduced,holds=hold.all(0),point=point.all(0),joint=joint.all(0),
          controlled=ok.all(0),with_release=(ok&exit0).all(0),tension_loss=(reduced&~hold.all(0)),
          strict24=strict.all(0),saturation=x("saturated").max(0)>0,peak=risk.mean(0),delta=delta.mean(0),
          high_force=tension.mean(0),position=x("point_mm").mean(0),force_error=x("force_rms").mean(0),
          snap_speed=v["early_speed"][:,:,1].mean(0),exit_error=v["error_end_mm"][:,:,1].mean(0),
          violations=(v["effort"]>v["effort"][:,:1]+1.e-7).any((0,2,3)))

def assemble(out):
    metrics=[];preds=[];options=[];early=[];all_time=[]
    for first in range(0,N_T,T_B):
        w=dep(f"seal{first}");x=dep(f"real{first}")
        all_time.extend(v["seconds"]for v in json.loads((w/"result.json").read_text())["data"])
        for i in range(first,first+T_B):
            d=dict(np.load(w/f"m{i}.npz"));a=dict(np.load(x/f"actual{i}.npz"))
            opts=examine(a)
            options.append([len(d["poses"]),np.any(opts["controlled"]),np.any(opts["with_release"])])
            ix=d["chosen"]
            metrics.append(dict(**{k:q[ix]for k,q in opts.items()},changed=ix!=0))
            # Only classifications on the unchanged counterfactual. No retrospective relabeling.
            r=a["load"][:,0,0];truth=float(r.mean())
            idx=int(a["bottleneck"][0,0,0])
            y=d["load"][:,0,0]
            forecasts=np.r_[d["static"][0],y]
            lead=int(a["onset"][0,0,0])-ACH
            ratio=np.max(abs(d["prepeak"][:,0,0]-a["prepeak"][None,0,0,0]),axis=1)
            h=a["pre"]
            early.append(h)
            preds.append(dict(risk=forecasts,actual=truth,lead=lead,index=idx,axis=d["bottleneck"][:,0,0],
                      prepeak_error=ratio,alarm=(r.min()>=LEVEL),below=(r.max()<LEVEL)))
    x=pack(metrics);d=pack(preds);O=np.asarray(options);before=np.stack(early)
    cols=("load_relief","holds","point","joint","controlled","with_release","tension_loss","strict24",
          "saturation","violations","changed")
    actions=[];reviews=[]
    eligible=before[:,:2].max(1)<LEVEL
    true=d["alarm"]
    for g,mask in (("all",np.ones(N_T,dtype=bool)),("clean_start",eligible),
                   ("risk",true&eligible),("low",np.arange(N_T)//4%2==0),("high",np.arange(N_T)//4%2==1)):
        if not mask.any():continue
        for j,name in enumerate(DECISIONS):
            values={k:(int(v[mask,j].sum())if k in cols else float(v[mask,j].mean()))for k,v in x.items()}
            actions.append(dict(group=g,method=name,n=int(mask.sum()),**values))
    for k,name in enumerate(("geometry",)+LIVE_DRIVES):
        for g,m in (("all",np.ones(N_T,dtype=bool)),("clean_start",eligible)):
            a=d["risk"][:,k]>=LEVEL
            alerts=m&a&true
            hit=int(alerts.sum())
            none=d["below"]
            reviews.append(dict(group=g,method=name,n=int(m.sum()),event=int(sum(true&m)),
                noevent=int(sum(none&m)),hit=hit,miss=int(sum(m&true&~a)),false=int(sum(m&none&a)),
                axis_correct_on_hits=int(sum(alerts&(d["axis"][:,k-1]==d["index"])))if k else "",
                median_lead_ms=np.median(d["lead"][alerts])if hit else "",
                ratio_mae=abs(d["risk"][m,k]-d["actual"][m]).mean(),
                maxaxis_mae=d["prepeak_error"][m,k-1].mean()if k else ""))
    compare=[]
    pairs=(("neural","physical"),("consensus","physical"),("consensus","geometry_if"),("risk_exit","geometry_if"),
           ("neural","geometry"),("geometry","fixed"))
    targets=("with_release","controlled","delta","high_force","position","snap_speed","force_error")
    count=len(pairs)*len(targets)
    for a,b in pairs:
        for k in targets:
            diff=x[k][:,DECISIONS.index(a)].astype(float)-x[k][:,DECISIONS.index(b)]
            gap=student.ppf(1.-.025/count,N_T-1)*diff.std(ddof=1)/np.sqrt(N_T)
            compare.append(dict(a=a,b=b,metric=k,n=N_T,mean=diff.mean(),low=diff.mean()-gap,high=diff.mean()+gap))
    export(out/"pull.csv",actions)
    export(out/"events.csv",reviews)
    export(out/"pairs.csv",compare)
    result(dict(root=T_ROOT,parents=N_T,pose_trials=int(O[:,0].sum()),opportunity=int(O[:,1].sum()),
                 with_release=int(O[:,2].sum()),pair_count=count,already_above=int(sum(~eligible)),
                 low_achieved=int(sum(before[:,2]<2.)),preload_rms_N=float(before[:,4].mean()),level=LEVEL,
                 decision_ms=ACH,action_ms=EARLIEST,all_models_and_paths_seconds=np.quantile(all_time,[.5,.95]).tolist()))
def plan():
    verify_graph("dxshift",True)
    jobs={f"v{i}":Task("mx_dxtether.py",("pilot",i),files=PULLFILES)for i in range(0,32,4)}
    tests=tuple(jobs)
    for i in range(0,N_T,T_B):
        jobs[f"seal{i}"]=Task("mx_dxtether.py",("lock",i),tests)
        jobs[f"real{i}"]=Task("mx_dxtether.py",("execute",i),(f"seal{i}",))
    jobs["summary"]=Task("mx_dxtether.py",("summary",),tuple(jobs))
    return jobs
if __name__=="__main__":
    k=sys.argv[1];out=Path(os.environ["MX_OUT"])
    i=int(sys.argv[2])if len(sys.argv)>2 else 0
    if k=="pilot":result(dict(first=i,values=[pilot(j)for j in range(i,i+4)]))
    elif k=="lock":seal(i,out)
    elif k=="execute":actual_paths(i,out)
    else:assemble(out)
