"""Post-hoc paired check. Retain every selected pose and withdraw extra lateral gain on unloading.
No access to the release flag from inside the controller. The simulated switch is applied by the evaluator.
"""
from mx_dxposture import *
import json
from scipy.stats import t as student
EXIT_KEYS=("lateral","geometry","neural13","physical_plus","neural_plus","exit_plus")
EXFILES=POST_FILES+("mx_dxposture.py",DIR/"dxposture/summary/done.json")

def withdrawal(d,t,pose,sub,mode):
    h=d["policy"];obj=t["actual"];obj.sub=sub
    q1,off,scale=pose
    q,b,point=path_for(h,q1,off)
    e=t["env"].copy()
    if mode=="drop":e[BREAK:,3:5]=0.
    h.restore(t["policy"]);obj.restore(t["initial"])
    obs=[];flags=[];trigger=END
    # Do not look at e, the counterfactual release time, or true measured force to change the gain.
    for j,stamp in enumerate(range(EARLIEST,END,50)):
        y=obj.x[OBS]+t["noise"][stamp//50]
        declining=h.reference[stamp]<h.reference[stamp-50]-1.e-9
        if declining:trigger=min(stamp,trigger)
        gains=HIGH if stamp<trigger else LOW
        u,log=act(h,y,stamp,q[j],b[j],point[j],scale/d["demand"],*gains)
        flags.append(log)
        obs.append(obj.step(u,e[stamp:stamp+50]))
    a=np.vstack(obs)
    v=pull_metrics(d,a,np.stack(flags))
    ix=BREAK-EARLIEST
    v["peak_first_packet"]=np.max(np.linalg.norm(a[ix:ix+50,18:24],axis=1))
    v["trigger"]=trigger
    return v

def run(first,out):
    src=verify(DIR/"dxposture"/f"l{first}")
    score0=verify(DIR/"dxposture"/f"r{first}")
    records=[]
    for i in range(first,first+NBL):
        v=dict(np.load(src/f"lock{i}.npz"))
        old=dict(np.load(score0/f"actual{i}.npz"))
        d,t,_=condition(ROOT_P,i)
        ix=[int(old["choice"][CONTROLS.index(k)])for k in EXIT_KEYS]
        dyn=[]
        for sub in (2,4):
            cache={}
            entries=[]
            for node in ix:
                a=v["poses"][node]
                if node not in cache:
                    cache[node]=pack([withdrawal(d,t,(a[:6],a[6],a[7]),sub,g)for g in SHOCK_NAMES])
                entries.append(cache[node])
            dyn.append(pack(entries))
        measured=pack(dyn)
        for k in ("peak_first_packet","trigger"):assert np.isfinite(measured[k]).all()
        for k in ("load","prepeak","point_mm","force_rms","tension","sustained"):
            np.testing.assert_allclose(measured[k],old[k][:,ix],rtol=1.e-10,atol=1.e-10)
        assert measured["trigger"].min()>=BREAK+50
        records.append(measured)
        plant.robot.cache_clear()
    save(out/"after.npz",**pack(records))
    result(dict(first=first,n=NBL))

def reduce_exit(out):
    records=[];old=[]
    for i in range(0,NPATH,NBL):
        with np.load(dep(f"e{i}")/"after.npz")as f:records.append(dict(f))
        s=verify(DIR/"dxposture"/f"r{i}")
        for j in range(i,i+NBL):
            with np.load(s/f"actual{j}.npz")as h:
                ix=[int(h["choice"][CONTROLS.index(k)])for k in EXIT_KEYS]
                old.append({k:h[k][:,ix]for k in records[0]if k in h})
    curr={k:np.concatenate([v[k]for v in records])for k in records[0]}
    prior=pack(old)
    conditions=prior["load"][:,:,0,0].min(1)>=LEVEL
    eligible=[];stats=[]
    for tag,y in (("before",prior),("after",curr)):
        s=[]
        for i in range(NPATH):
            q={k:v[i]for k,v in y.items()}
            q["demand"]=tether_demand[i]
            s.append(examine(q))
        s=pack(s)
        eligible.append(s)
        for group,mask in (("all",np.ones(NPATH,dtype=bool)),("risk",conditions)):
            for j,name in enumerate(EXIT_KEYS):
                stats.append(dict(version=tag,group=group,policy=name,n=int(mask.sum()),
                   held=int(s["controlled"][mask,j].sum()),exit_success=int(s["with_release"][mask,j].sum()),
                   strict24=int(s["strict24"][mask,j].sum()),early_speed=s["snap_speed"][mask,j].mean(),
                   final_mm=s["exit_error"][mask,j].mean(),peak_ratio=s["peak"][mask,j].mean(),
                   worst_final_mm=y["error_end_mm"][mask,:,j,1].max()))
    pairs=[]
    for i,k in enumerate(EXIT_KEYS):
        for name in ("with_release","snap_speed","exit_error"):
            v=eligible[1][name][:,i].astype(float)-eligible[0][name][:,i]
            r=student.ppf(1.-.025/(3*len(EXIT_KEYS)),NPATH-1)*v.std(ddof=1)/np.sqrt(NPATH)
            pairs.append(dict(method=k,metric=name,n=NPATH,mean=v.mean(),lo=v.mean()-r,hi=v.mean()+r))
    export(out/"withdraw.csv",stats)
    export(out/"compare.csv",pairs)
    result(dict(root=ROOT_P,n=NPATH,programs=EXIT_KEYS,earliest=int(curr["trigger"].min()),latest=int(curr["trigger"].max()),
            peak_in_first50_ratio=float(np.mean(curr["peak_first_packet"][:,:,:,1]/np.maximum(
                curr["early_speed"][:,:,:,1],1.e-8))),retroactive=False))

def plan():
    verify_graph("dxposture",True)
    jobs={f"e{i}":Task("mx_dxexit.py",(i,),files=EXFILES+(DIR/"dxposture"/f"l{i}"/"done.json",DIR/"dxposture"/f"r{i}"/"done.json"))
          for i in range(0,NPATH,NBL)}
    jobs["summary"]=Task("mx_dxexit.py",("summary",),tuple(jobs))
    return jobs
if __name__=="__main__":
    key=sys.argv[1];out=Path(os.environ["MX_OUT"])
    if key=="summary":
        tether_demand=[design(ROOT_P,i)[2]for i in range(NPATH)]
        reduce_exit(out)
    else:run(int(key),out)
