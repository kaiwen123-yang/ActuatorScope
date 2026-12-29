"""One real wall-clock timeline per controller. No parallel episodes during the clock stage."""
from dx_streamclock import *
RR_M=4
STAMPS=("start_delay","compute","ready","simulation")
def execute_all(out):
    nets=stream_models()
    sample=fresh_case(3,RT_SEED-1)
    for k in LIVE_SET:paced_d(sample,k,nets)
    order=np.random.default_rng([RT_SEED,8302])
    batch=[]
    for i in range(RT_N):
        data=fresh_case(i)
        outcomes=[None]*len(LIVE_SET)
        for index in order.permutation(len(LIVE_SET)):
            k=LIVE_SET[index]
            a,start=statcpu()
            packet=paced_d(data,k,nets,"timed")
            b,stop=statcpu()
            assert np.array_equal(packet["times"][:,2]>50.,packet["late"])
            outcomes[index]=dict(**packet,cpu=1.e-6*(b-a)/(stop-start))
        batch.append(pack(outcomes))
        plant.robot.cache_clear()
        if (i+1)%RR_M==0:
            rec=pack(batch);batch=[]
            save(out/f"p{i+1-RR_M}.npz",**rec)
            print(i,rec["late"].sum((0,2)),flush=True)
    result(dict(episodes=RT_N*len(LIVE_SET),packets=RT_N*len(LIVE_SET)*LC,methods=LIVE_SET))

def verify_cases(first,out):
    nets=stream_models()
    p=dict(np.load(dep("clock")/f"p{first}.npz"))
    active=[];errors=[]
    for row in range(RR_M):
        data=fresh_case(first+row)
        methods=[]
        for j,k in enumerate(LIVE_SET):
            mask=p["late"][row,j]
            ref=paced_d(data,k,nets,"replay",mask)
            gap=max(abs(ref["y"]-p["y"][row,j]).max(),abs(ref["commands"]-p["commands"][row,j]).max())
            assert gap<1.e-8,(first,row,j,gap)
            errors.append(gap)
            dense=paced_d(data,k,nets,"replay",mask,4)
            if mask.any():
                baseline=paced_d(data,k,nets)
                densebase=paced_d(data,k,nets,sub=4)
            else:baseline,densebase=ref,dense
            methods.append(np.array([[ref["y"],dense["y"]],[baseline["y"],densebase["y"]]]))
        active.append(methods)
        plant.robot.cache_clear()
    values=np.array(active)
    assert values.shape==(RR_M,len(LIVE_SET),2,2,40)
    assert np.isfinite(values).all()
    save(out/"actual.npz",values=values)
    result(dict(first=first,n=RR_M,methods=len(LIVE_SET),max_error=max(errors)))

def statistics(out):
    ids=list(range(0,RT_N,RR_M))
    parts=[dict(np.load(dep("clock")/f"p{i}.npz"))for i in ids]
    observed={k:np.concatenate([q[k]for q in parts])for k in parts[0]}
    v=np.concatenate([np.load(dep(f"a{i}")/"actual.npz")["values"]for i in ids])
    delays=[];runs=[];controls=[];tests=[];records=[]
    for j,k in enumerate(LIVE_SET):
        clocks=observed["times"][:,j]
        late=observed["late"][:,j]
        n=(~late.any(1))
        timecolumns=([("warm_history",observed["warm"][:,j]),("first_reference",observed["reference"][:,j]),
                     ("first_ready",clocks[:,0,2]),("worst",clocks[:,:,2].max(1)),("information",clocks[:,PREP_K,2])]+
                     [(h,clocks[:,:,q])for q,h in enumerate(STAMPS)])
        for component,c in timecolumns:
            delays.append(dict(method=k,component=component,n=int(c.size),median_ms=np.median(c),p95_ms=np.quantile(c,.95),
                     p99_ms=np.quantile(c,.99),max_ms=c.max(),over50=int((c>50.).sum())))
        hold=(np.max(abs(observed["commands"][:,j,:-1]-observed["proposal"][:,j]),axis=-1)>1.e-9)
        runs.append(dict(method=k,n=len(n),steps=late.size,late=int(late.sum()),on_time=int(n.sum()),
               step0_late=int(late[:,0].sum()),next_held=int(late[:,:-1].sum()),
               held_nonzero=int((late[:,:-1]&hold).sum()),info_late=int(late[:,PREP_K].sum()),
               max_density_gap=abs(v[:,j,0,0,0]-v[:,j,0,1,0]).max(),
               mean_group_cpu=observed["cpu"][:,j].mean(),max_group_cpu=observed["cpu"][:,j].max()))
        for b,tag in enumerate(("with_timing","ideal")):
            a=v[:,j,b]
            base=v[:,0,b]
            marks=joint_contact(a,base)
            ct={q:int(f.any(1).sum())if q in ("burden","over5")else int(f.all(1).sum())for q,f in marks.items()}
            controls.append(dict(method=k,timing=tag,n=len(n),**ct,
                    task_and_time=int((marks["task"].all(1)&n).sum())if not b else "",
                    joint_and_time=int((marks["joint"].all(1)&n).sum())if not b else "",
                    **dict(zip(NAMES_C,a.mean((0,1))[:16])),avg_cost=preference(a).mean(),
                    max_peak=a[...,4].max(),worst_I=(a[...,28:34]-base[...,28:34]).max(),
                    worst_T=(a[...,34:]-base[...,34:]).max()))
        for b,c in (("ideal",v[:,j,1]),("timed_static",v[:,0,0]),("ideal_static",v[:,0,1]),("timed_gru",v[:,3,0])):
            for h in (0,1,2,3,4,5,7):
                d=(v[:,j,0,:,h]-c[:,:,h]).mean(1)
                tests.append((dict(method=k,reference=b,metric=NAMES_C[h]),d))
    for code,d in tests:
        h=student.ppf(1.-.025/len(tests),len(d)-1)*d.std(ddof=1)/np.sqrt(len(d))
        records.append(dict(**code,n=len(d),delta=d.mean(),lo=d.mean()-h,hi=d.mean()+h,lower=int(sum(d<0.))))
    export(out/"times.csv",delays);export(out/"runs.csv",runs);export(out/"effects.csv",controls)
    export(out/"contrasts.csv",records)
    result(dict(root=RT_SEED,n=RT_N,conditions=RT_MODES,methods=LIVE_SET,period_ms=50,
        max_replay=max(json.loads((dep(f"a{i}")/"result.json").read_text())["max_error"]for i in ids),
        comparisons=len(tests),clock=json.loads((dep("clock")/"result.json").read_text())))
def plan():
    for g in ("dxcache","dxjointpulse","dxduocontrol"):verify_graph(g,True)
    jobs={"clock":Task("mx_dxstreamclock.py",("clock",),files=RT_FILES)}
    for i in range(0,RT_N,RR_M):
        jobs[f"a{i}"]=Task("mx_dxstreamclock.py",(i,),("clock",))
    jobs["summary"]=Task("mx_dxstreamclock.py",("summary",),tuple(jobs))
    return jobs
if __name__=="__main__":
    ask=sys.argv[1];out=Path(os.environ["MX_OUT"])
    if ask=="clock":execute_all(out)
    elif ask=="summary":statistics(out)
    else:verify_cases(int(ask),out)
