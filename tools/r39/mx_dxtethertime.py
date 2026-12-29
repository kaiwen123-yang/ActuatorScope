"""Paced deadlines for a single load-risk decision. Actual consequences indexed after locking all choices."""
import json
from dx_tethertime import *
from mx_dxdirection import N_DIR,B_DIR

RUNTIMES=("phys4","neural4","neural_full","neural_coarse")
TIMEDFILES=NFL+("mx_dxdirection.py",DIR/"dxdirection/summary/done.json")

def sample_decision(d,model,style,pool):
    start=time.perf_counter
    t0=start()
    z,j=model
    bank=PullBank(d,z,j,workers=4)
    geometry=equilibrium(d["policy"],bank.poses)
    subset=np.r_[0,1+np.argsort(geometry[1:])[:3]]
    t1=start()
    # Command tape through 1.00s received. The fixture stiffness itself is not provided.
    bank.propagate(d,estimate_stiffness(d))
    alert=bank.forecast([0],None,1 if style=="neural_coarse"else 2,0)
    high=bool(alert["load"][0,0]>=LEVEL)
    axis=int(alert["prepeak"][0,0].argmax())
    t2=start()
    selected=0
    if high:
        ids=np.arange(len(bank.poses))if style=="neural_full"else subset
        scores=bank.forecast(ids,pool,1 if style=="neural_coarse"else 2,1)
        selected=int(ids[choose_risk(scores,d["demand"])])
    end=start()
    timings=np.asarray([t1-t0,t2-t1,end-t1])*1000.
    # If setup runs over the one second before the decision, carry its delay forward.
    over=max(0.,timings[0]-1000.)
    timings[1:]+=over
    late=timings[2]>500.
    return dict(ms=timings,selected=selected,committed=0 if late else selected,late=late,high=high,axis=axis,
                peak=alert["load"][0,0],onset=alert["onset"][0,0])

def parity(first):
    W=load_hard(verify(DIR/"dxshift/weights"))["paired_40401"]
    rows=[]
    with ThreadPoolExecutor(3)as pool:
        for i in range(first,first+4):
            d,t,meta=condition(DIR_SEED,i)
            z,j=descriptions(d,W)[2]
            pred,choice,times=decision(d,z,j,pool,4)
            reference=verify(DIR/"dxdirection"/f"a{i//B_DIR*B_DIR}")
            with np.load(reference/f"m{i}.npz")as a:
                err=max(float(abs(value-a[k][2]).max())for k,value in pred.items())
                assert err<1.e-7,(i,err)
                matching={key:a[key][2]for key in RISK_COLS}
                assert choice==choose_pose([matching],d["demand"],True)
            rows.append(err)
            plant.robot.cache_clear()
    result(dict(first=first,errors=rows))

def clock(out):
    W=load_hard(verify(DIR/"dxshift/weights"))["paired_40401"]
    native_tether()
    rng=np.random.default_rng(4019235)
    block=[]
    with ThreadPoolExecutor(3)as pool:
        warm=condition(4019212,3)[0]
        m=descriptions(warm,W)[2]
        for k in RUNTIMES:sample_decision(warm,m,k,pool)
        for i in range(N_DIR):
            d,t,meta=condition(DIR_SEED,i)
            # Drive estimates are obtained from the completed preceding 2.4s calibration motion.
            models=descriptions(d,W)[1:]
            ordered=[None]*len(RUNTIMES)
            for k in rng.permutation(len(RUNTIMES)):
                kind=RUNTIMES[k]
                a,t0=statcpu()
                v=sample_decision(d,models[int(kind!="phys4")],kind,pool)
                b,t1=statcpu()
                ordered[k]=dict(**v,load=(b-a)*1.e-6/(t1-t0))
            block.append(pack(ordered))
            if i%8==7:
                r=pack(block)
                print(i,r["late"].sum(0),flush=True)
                save(out/f"block{i-7}.npz",**r);block=[]
            plant.robot.cache_clear()
    assert not block
    result(dict(seed=DIR_SEED,n=N_DIR,versions=RUNTIMES,requests=len(RUNTIMES)*N_DIR))

def outcomes(out):
    a=[dict(np.load(dep("clock")/f"block{i}.npz"))for i in range(0,N_DIR,8)]
    v={k:np.concatenate([r[k]for r in a])for k in a[0]}
    early=[];true=[];none=[];axes=[];initial=[];bench=[];possible=[];lead=[]
    for i in range(N_DIR):
        src=verify(DIR/"dxdirection"/f"b{i//B_DIR*B_DIR}",False)
        y=dict(np.load(src/f"real{i}.npz"))
        t=examine(y)
        ix=np.r_[v["selected"][i],v["committed"][i]]
        early.append(max(y["pre"][:2])<LEVEL)
        true.append(bool(y["load"][:,0,0].min()>=LEVEL))
        none.append(bool(y["load"][:,0,0].max()<LEVEL))
        lead.append(float(y["onset"][:,0,0].mean()-ACH))
        axes.append(int(y["bottleneck"][0,0,0])if y["bottleneck"][0,0,0]==y["bottleneck"][1,0,0]else -1)
        bench.append(dict(**{k:r[ix]for k,r in t.items()},changed=ix!=0))
        possible.append([bool(t[k].any())for k in ("controlled","with_release")])
    early,true,none,axes,lead=map(np.array,(early,true,none,axes,lead))
    c=pack(bench)
    stats=[];time_rows=[];alarms=[]
    for j,code in enumerate(RUNTIMES):
        t=v["ms"][:,j]
        for h,tag in enumerate(("setup","warning","pose_selection")):
            q=t[:,h]
            time_rows.append(dict(model=code,stage=tag,n=len(q),median_ms=np.median(q),p95_ms=np.quantile(q,.95),
                                  p99_ms=np.quantile(q,.99),worst_ms=q.max(),over50=int(sum(q>50.)),over500=int(sum(q>500.)),
                                  cores=v["load"][:,j].mean()))
        for name,mask in (("all",np.ones(N_DIR,bool)),("clean",early),("risk",early&true)):
            for k,label in enumerate(("uncapped","committed")):
                q=j+len(RUNTIMES)*k
                stats.append(dict(model=code,method=label,group=name,n=int(mask.sum()),
                   changed=int(c["changed"][mask,q].sum()),reduced=int(c["load_relief"][mask,q].sum()),
                   held=int(c["controlled"][mask,q].sum()),exit=int(c["with_release"][mask,q].sum()),
                   strict=int(c["strict24"][mask,q].sum()),transfer=int(c["violations"][mask,q].sum()),
                   force_loss=int(c["tension_loss"][mask,q].sum()),delta=c["delta"][mask,q].mean()))
        valid=early&true
        hit=valid&v["high"][:,j]
        signed=hit&(v["axis"][:,j]==axes)
        reminders=lead-t[:,1]
        alarms.append(dict(model=code,parents=N_DIR,eligible=int(early.sum()),event=int(valid.sum()),
             below=int((early&none).sum()),hit=int(hit.sum()),false=int((early&none&v["high"][:,j]).sum()),
             ready_in_50=int(sum(hit&(t[:,1]<=50.))),in_time=int(sum(hit&(reminders>0.))),
             min_lead_ms=reminders[hit].min(),median_lead_ms=np.median(reminders[hit]),
             stable_axis=int(sum(valid&(axes>=0))),alarm_and_axis=int(sum(signed))))
    export(out/"time.csv",time_rows)
    export(out/"controls.csv",stats)
    export(out/"alerts.csv",alarms)
    parity0=max(max(json.loads((dep(f"check{i}")/"result.json").read_text())["errors"])for i in range(0,24,4))
    result(dict(seed=DIR_SEED,n=N_DIR,methods=RUNTIMES,parity=parity0,signal_ms=ACH,first_pose_ms=EARLIEST,
              warnings_use_measured_compute=True,threads=4))
def plan():
    verify_graph("dxdirection",True)
    jobs={f"check{i}":Task("mx_dxtethertime.py",("check",i),files=TIMEDFILES,cpu=4)for i in range(0,24,4)}
    jobs["clock"]=Task("mx_dxtethertime.py",("clock",),tuple(jobs),cpu=4)
    jobs["summary"]=Task("mx_dxtethertime.py",("summary",),tuple(jobs))
    return jobs
if __name__=="__main__":
    k=sys.argv[1];out=Path(os.environ["MX_OUT"])
    if k=="check":parity(int(sys.argv[2]))
    elif k=="clock":clock(out)
    else:outcomes(out)
