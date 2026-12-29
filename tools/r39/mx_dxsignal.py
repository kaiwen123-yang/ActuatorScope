"""Measure repeated actuator feedback choices in a paced simulated episode.
Compare the trajectory actually realized after any late policy fallback with its no-deadline twin.
"""
from dx_signal import *

P_CLOCK=4018251
N_CLOCK=96
TIMING_METHOD=("physical","rollout_joint","rollout_parallel","rollout_lowcost","raw_joint")
IKEYS=(0,1,2,3,4,5,6,9,10,11,13,14,15,*range(16,40))

def run_clock(out):
    models,cfg=weights(verify(DIR/"dxlawctl/models"))
    bankfn();predicted_contact()
    rnd=np.random.default_rng([P_CLOCK,4233])
    with ThreadPoolExecutor(3)as pool:
        t=trial(P_CLOCK+1,1,"rate","linear")
        z,j=calibrate(t)
        execute_online(t,z,j,"rollout_joint",models,cfg["gate"],4,pool,False)
        records=[]
        for i in range(N_CLOCK):
            tr=trial(P_CLOCK,i,C_DRIVER[i%4],PHASES[(i//4)%3])
            z,j=calibrate(tr);m=[None]*len(TIMING_METHOD)
            for idx in rnd.permutation(len(m)):
                k=TIMING_METHOD[idx]
                policy=k if idx in (0,1,4)else "rollout_joint"
                workers=4 if idx in (2,3)else 1
                sub=1 if idx==3 else 2
                a,start=statcpu()
                e=execute_online(tr,z,j,policy,models,cfg["gate"],workers,pool,True,sub)
                b,stop=statcpu()
                mask=e["timing"][list(FORK_TICKS),0]>50.
                np.testing.assert_array_equal(e["selected"],np.where(mask,0,e["proposed"]))
                m[idx]=dict(**e,cpu=(b-a)*1.e-6/(stop-start))
            records.append(dict(**pack(m),z=z,mode=j))
            plant.robot.cache_clear()
            if i%4==3:
                data=pack(records);records=[]
                save(out/f"p{i-3}.npz",**data)
                print(i,(data["timing"][:,:,list(FORK_TICKS),0]>50.).sum((0,2)),flush=True)
    result(dict(parents=N_CLOCK,methods=TIMING_METHOD,requests=N_CLOCK*len(TIMING_METHOD)*len(FORK_TICKS)))

def validate(first,out):
    data=dict(np.load(dep("clock")/f"p{first}.npz"))
    models,cfg=weights(verify(DIR/"dxlawctl/models"))
    result0=[];error=[]
    for j in range(4):
        i=j+first
        tr=trial(P_CLOCK,i,C_DRIVER[i%4],PHASES[(i//4)%3])
        z,k=data["z"][j],int(data["mode"][j])
        ref=np.zeros(len(FORK_TICKS),int)
        base=np.stack([replay_timed(tr,z,k,"base",ref,sub)[0]for sub in (2,4)])
        record=[base]
        for w,mode in enumerate(TIMING_METHOD):
            a=data["selected"][j,w]
            y,u=replay_timed(tr,z,k,mode,a,2)
            diff=max(abs(data["y"][j,w,list(IKEYS)]-y[list(IKEYS)]).max(),abs(u-data["wire"][j,w]).max())
            assert diff<1.e-8,diff
            error.append(diff)
            record.append(np.stack([y,replay_timed(tr,z,k,mode,a,4)[0]]))
        for w,mode in enumerate(TIMING_METHOD):
            policy=mode if w in (0,1,4)else "rollout_joint"
            r=execute_online(tr,z,k,policy,models,cfg["gate"],1,None,False,1 if w==3 else 2)
            selected=r["selected"]
            y=np.stack([replay_timed(tr,z,k,mode,selected,sub)[0]for sub in (2,4)])
            record.append(y)
        result0.append(np.stack(record,1));plant.robot.cache_clear()
    v=np.stack(result0)
    save(out/"actual.npz",real=v)
    result(dict(first=first,n=4,replay=float(max(error))))

def stats(out):
    chunks=list(range(0,N_CLOCK,4))
    audits=[dict(np.load(dep("clock")/f"p{k}.npz"))for k in chunks]
    online={k:np.concatenate([r[k]for r in audits])for k in audits[0]}
    actual0=np.concatenate([np.load(dep(f"a{i}")/"actual.npz")["real"]for i in chunks])
    rows=[];controls=[]
    for j,method in enumerate(TIMING_METHOD):
        q=online["timing"][:,j]
        sensors=q[:,list(FORK_TICKS),0]
        missed=sensors>50.
        decisions=online["selected"][:,j]
        assert np.all(decisions[missed]==0)
        for tag,v in (("setup",online["setup"][:,j]),("build_reference",online["reference_ms"][:,j]),
                      ("sensing",q[:,:,0]),("decision",sensors),("low_level",q[:,:,3]),
                      ("simulation",q[:,:,5]),("worst_request",sensors.max(1))):
            rows.append(dict(method=method,component=tag,n=v.size,median_ms=np.median(v),p95_ms=np.quantile(v,.95),
                    p99_ms=np.quantile(v,.99),max_ms=v.max(),over_50=int(np.sum(v>50.)),cpu=online["cpu"][:,j].mean()))
        for idx,band in enumerate(("paced","unpaced")):
            b=actual0[:,:,0]
            a=actual0[:,:,1+j+idx*len(TIMING_METHOD)]
            indicators=joint_contact(a,b)
            marks={k:int(t.any(1).sum())if k in ("burden","over5")else int(t.all(1).sum())for k,t in indicators.items()}
            controls.append(dict(method=method,band=band,n=len(b),**marks,F_all_N=a[:,:,0].mean(),F_slide_N=a[:,:,1].mean(),
                   xy_mm=a[:,:,3].mean(),peak_N=a[:,:,4].mean(),ref_F_all_N=b[:,:,0].mean(),ref_F_slide_N=b[:,:,1].mean(),
                   ref_xy_mm=b[:,:,3].mean(),ref_peak_N=b[:,:,4].mean(),
                   late=int(missed.sum())if idx==0 else "",anylate=int(missed.any(1).sum())if idx==0 else "",
                   selected=int((decisions>0).sum())if idx==0 else "",denominator=missed.size))
    export(out/"timing.csv",rows);export(out/"actual.csv",controls)
    result(dict(seed=P_CLOCK,n=N_CLOCK,methods=TIMING_METHOD,cut_ticks=FORK_TICKS,
           max_error=max(json.loads((dep(f"a{i}")/"result.json").read_text())["replay"]for i in chunks)))
def plan():
    verify_graph("dxlawctl",True)
    jobs={"clock":Task("mx_dxsignal.py",("clock",),files=LIVE_FILES,cpu=4)}
    for i in range(0,N_CLOCK,4):jobs[f"a{i}"]=Task("mx_dxsignal.py",(i,),("clock",))
    jobs["summary"]=Task("mx_dxsignal.py",("summary",),tuple(jobs))
    return jobs
if __name__=="__main__":
    k=sys.argv[1];out=Path(os.environ["MX_OUT"])
    if k=="clock":run_clock(out)
    elif k=="summary":stats(out)
    else:validate(int(k),out)
