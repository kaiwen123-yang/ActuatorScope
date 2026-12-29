"""Full closed-loop speed of a local observation step vs the prior nonlinear observer.
No other timed rollout executes concurrently inside this graph. Each tested method receives its own feedback.
"""
from dx_fastphase import *

QC_G=4
def run_main(out):
    q=late_config()
    probe=paired_initial(17,HQ-1)
    tests=[]
    quick_lib()
    for opt in LIVE_Q:
        b=actual_clock(probe,q,opt)
        if not opt[1]:
            m,r=operate_phase(*probe[:4],opt[0],q[0][opt[0]],q[1],scale=opt[0]!="static",record=True)
            error=max(abs(m[:40]-b["y"]).max(),abs(r[4]-b["cmd"]).max())
            assert error<1.e-8,(opt,error)
            tests.append(float(error))
        c=actual_clock(probe,q,opt,mask=(np.arange(LC)%8==0))
        assert c["hold"].sum()==8
    rng=np.random.default_rng([HQ,13])
    batch=[]
    for i in range(NQ):
        sample=paired_initial(i)
        cases=[None]*len(LIVE_Q)
        for m in rng.permutation(len(LIVE_Q)):
            d=actual_clock(sample,q,LIVE_Q[m],pace=True)
            np.testing.assert_array_equal(d["ms"][:,3]>50.,d["hold"])
            cases[m]=d
        batch.append(pack(cases))
        plant.robot.cache_clear()
        if not (i+1)%QC_G:
            values=pack(batch);batch=[]
            save(out/f"p{i+1-QC_G}.npz",**values)
            print(i,values["hold"].sum((0,2)),flush=True)
    result(dict(seed=HQ,n=NQ,methods=LABEL_Q,max_pilot=max(tests),forced_masks=len(LIVE_Q)))

def validation(first,out):
    d=dict(np.load(dep("clock")/f"p{first}.npz"))
    q=late_config();records=[];gap=[]
    for j in range(QC_G):
        sample=paired_initial(first+j)
        values=[]
        for a,m in enumerate(LIVE_Q):
            mask=d["hold"][j,a]
            x=actual_clock(sample,q,m,mask=mask)
            err=max(abs(x["y"]-d["y"][j,a]).max(),abs(x["cmd"]-d["cmd"][j,a]).max())
            assert err<1.e-8
            gap.append(float(err))
            r=actual_clock(sample,q,m,mask=mask,sub=4)
            if mask.any():
                u=actual_clock(sample,q,m)
                v=actual_clock(sample,q,m,sub=4)
            else:u,v=x,r
            values.append([[x["y"],r["y"]],[u["y"],v["y"]]])
        records.append(values);plant.robot.cache_clear()
    y=np.array(records)
    assert y.shape==(QC_G,len(LIVE_Q),2,2,40)and np.isfinite(y).all()
    save(out/"results.npz",y=y)
    result(dict(first=first,error=max(gap)))

def overall(out):
    ids=range(0,NQ,QC_G)
    parts=[dict(np.load(dep("clock")/f"p{i}.npz"))for i in ids]
    def join(k):return np.concatenate([p[k]for p in parts])
    ms=join("ms");holds=join("hold");loads=join("group_cpu")
    cmd=join("cmd");next0=join("desired")
    y=np.concatenate([np.load(dep(f"v{i}")/"results.npz")["y"]for i in ids])
    rows=[];details=[];criteria=[];tests=[];comparisons=[]
    for j,key in enumerate(LABEL_Q):
        t=ms[:,j];flag=holds[:,j]
        clean=~flag.any(1)
        different=(abs(cmd[:,j,:-1]-next0[:,j,:-1]).max(2)>1.e-9)
        rows.append(dict(method=key,n=NQ,packets=int(flag.size),late=int(flag.sum()),
              complete=int(clean.sum()),first_late=int(flag[:,0].sum()),commands_held=int(flag[:,:-1].sum()),
              nontrivial_hold=int((flag[:,:-1]&different).sum()),thread_over50=int((t[...,2]>50.).sum()),
              starts_over1=int((t[...,0]>1.).sum()),mean_group_cpu=loads[:,j].mean()))
        for field,v in (("all",t[...,3]),("post_init",t[:,1:,3]),("thread",t[...,2]),("first",t[:,0,3]),
                   ("start_delay",t[...,0]),("history",join("setup_ms")[:,j]),("simulation",t[...,4]),
                   ("elapsed_minus_thread",t[...,1]-t[...,2])):
            details.append(dict(method=key,segment=field,n=int(v.size),median=np.median(v),
                      p95=np.quantile(v,.95),p99=np.quantile(v,.99),peak=v.max(),over_50=int((v>50.).sum())))
        for a,b in enumerate(("timed","unpaced")):
            val=y[:,j,a]
            for ref in (0,1):
                base=y[:,ref,a]
                marks=joint_contact(val,base)
                counts={k:int(f.any(1).sum())if k in ("over5","burden")else int(f.all(1).sum())for k,f in marks.items()}
                criteria.append(dict(method=key,baseline=LABEL_Q[ref],timeline=b,n=NQ,**counts,
                       task_timely=int((clean&marks["task"].all(1)).sum())if not a else "",
                       joint_timely=int((clean&marks["joint"].all(1)).sum())if not a else "",
                       **dict(zip(NAMES_C,val.mean((0,1))[:16])),cost=preference(val).mean(),
                       worst_pressure=val[...,4].max(),worst_amps=(val[...,28:34]-base[...,28:34]).max(),
                       worst_shaft=(val[...,34:40]-base[...,34:40]).max()))
    for j,k in ((2,1),(4,3),(6,5),(3,1),(5,1),(4,2),(6,2)):
        meta=dict(method=LABEL_Q[j],baseline=LABEL_Q[k])
        for m,name in ((2,"thread_mean_ms"),(3,"mean_ms")):
            tests.append((dict(**meta,metric=name),(ms[:,j,:,m]-ms[:,k,:,m]).mean(1)))
        tests.append((dict(**meta,metric="miss_rate"),(holds[:,j].astype(float)-holds[:,k]).mean(1)))
        for i,name in enumerate(("timed","unpaced")):
            for v in (0,1,3,4,7):
                tests.append((dict(**meta,metric=name+"_"+NAMES_C[v]),(y[:,j,i,:,v]-y[:,k,i,:,v]).mean(1)))
    for meta,d in tests:
        e=student.ppf(1.-.025/len(tests),len(d)-1)*d.std(ddof=1)/np.sqrt(len(d))
        comparisons.append(dict(**meta,n=len(d),delta=d.mean(),lo=d.mean()-e,hi=d.mean()+e,lower=int((d<0.).sum())))
    export(out/"totals.csv",rows);export(out/"times.csv",details)
    export(out/"performance.csv",criteria);export(out/"pairs.csv",comparisons)
    result(dict(seed=HQ,n=NQ,modes=ENV_Q,methods=LIVE_Q,period_ms=50,comparisons=len(tests),
          pilot=json.loads((dep("clock")/"result.json").read_text()),
          error=max(json.loads((dep(f"v{i}")/"result.json").read_text())["error"]for i in ids)))

def plan():
    for g in ("dxphasecal","dxphasetest","dxquickcheck"):verify_graph(g,True)
    jobs={"clock":Task("mx_dxrateclock.py",("clock",),files=LIVE_FILES_Q)}
    for i in range(0,NQ,QC_G):jobs[f"v{i}"]=Task("mx_dxrateclock.py",(i,),("clock",))
    jobs["summary"]=Task("mx_dxrateclock.py",("summary",),tuple(jobs))
    return jobs
if __name__=="__main__":
    arg=sys.argv[1];out=Path(os.environ["MX_OUT"])
    if arg=="clock":run_main(out)
    elif arg=="summary":overall(out)
    else:validation(int(arg),out)
