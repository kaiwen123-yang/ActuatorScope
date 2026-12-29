"""Chronological single stream and independent numerical replay of scheduled future edits."""
from dx_issue import *
from scipy.stats import t as student
IC_PAIRS=((3,0),(4,0),(5,0),(6,0),(7,0),(8,0),(6,1),(6,2),(8,2),(6,5),(6,3),(6,4),(7,6),(8,6),(2,1))

def pilot_clock(setup):
    sample=issue_sample(ISSUE_SEED-1,7)
    tr,z,j,sign=sample
    p,rec,labels,_=contact_input(tr,z,j,*setup)
    clear=np.zeros(LC,dtype=bool)
    errors=[];admission=[]
    for which,opt in enumerate(ISSUE_SET):
        key,lag,mode,n=opt
        x=execute_issue(sample,setup,opt,replay=(clear,True))
        if n or key=="static":
            delta=np.zeros((44,6))
            if n:
                source=estimate_law(p,labels["mean_950"if key=="grid"else "curve_950"])
                delta,_=advice(source,lag,mode,n)
            m,raw=apply_horizon(tr,p,rec,delta)
            errors.append(max(abs(raw[-1]-x["cmd"]).max(),abs(m[:7]-x["y"][:7]).max()))
        if n:
            blocked=execute_issue(sample,setup,opt,replay=(clear,False))
            nominal=execute_issue(sample,setup,ISSUE_SET[0],replay=(clear,False))
            np.testing.assert_array_equal(blocked["cmd"],nominal["cmd"])
            late=execute_issue(sample,setup,opt,replay=(np.arange(LC)==17,True))
            assert not late["solution"][7]and not late["solution"][5]
            admission.append(which)
    assert max(errors)<1.e-7,errors
    return dict(upper=max(errors),matched=len(errors),fallback=admission)

def paced(out):
    setup=read_fut();quick_lib()
    pilot=pilot_clock(setup)
    rng=np.random.default_rng([ISSUE_SEED,2499])
    batch=[]
    with ThreadPoolExecutor(max_workers=1)as worker,ThreadPoolExecutor(max_workers=4)as branches:
        worker.submit(int,0).result()
        list(branches.map(int,range(4)))
        for i in range(ISSUE_N):
            sample=issue_sample(ISSUE_SEED,i)
            group=[None]*len(ISSUE_SET)
            for k in rng.permutation(len(group)):
                u=execute_issue(sample,setup,ISSUE_SET[k],worker,branches)
                np.testing.assert_array_equal(u["mask"],u["ms"][:,0]>50.)
                group[k]=u
            batch.append(pack(group));plant.robot.cache_clear()
            if not (i+1)%ISSUE_B:
                a=pack(batch);batch=[]
                save(out/f"part{i+1-ISSUE_B}.npz",**a)
                print(i,a["mask"].sum((0,2)),a["solution"][:,:,7].sum(0).astype(int),flush=True)
    result(dict(pilot=pilot,n=ISSUE_N,methods=ISSUE_NAMES,seed=ISSUE_SEED))

def replay_group(first,out):
    a=dict(np.load(dep("timed")/f"part{first}.npz"))
    setup=read_fut()
    batch=[];errors=[];count=0
    for j in range(ISSUE_B):
        sample=issue_sample(ISSUE_SEED,first+j)
        group=[]
        for k,opt in enumerate(ISSUE_SET):
            status=(a["mask"][j,k],a["solution"][j,k,3])
            x=execute_issue(sample,setup,opt,replay=status)
            diff=max(abs(x["cmd"]-a["cmd"][j,k]).max(),abs(x["y"]-a["y"][j,k]).max())
            assert diff<1.e-7,(diff,first+j,k)
            errors.append(float(diff))
            y=execute_issue(sample,setup,opt,replay=status,sub=4)
            # Distinct state histories may make a different choice at the refined integration density.
            count+=int(x["solution"][7]!=y["solution"][7])
            group.append([x["y"],y["y"]])
        batch.append(group);plant.robot.cache_clear()
    y=np.array(batch)
    assert y.shape==(ISSUE_B,len(ISSUE_SET),2,40)and np.isfinite(y).all()
    save(out/"scores.npz",y=y)
    result(dict(first=first,maximum=max(errors),different_edit=count))

def grade_issue(out):
    blocks=range(0,ISSUE_N,ISSUE_B)
    a=[dict(np.load(dep("timed")/f"part{i}.npz"))for i in blocks]
    v=np.concatenate([np.load(dep(f"r{i}")/"scores.npz")["y"]for i in blocks])
    details=[json.loads((dep(f"r{i}")/"result.json").read_text())for i in blocks]
    merged=lambda name:np.concatenate([q[name]for q in a])
    mask=merged("mask");ms=merged("ms");info=merged("solution");prep=merged("prep_ms")
    outcomes=[];times=[];reads=[];points=[];pairs=[];tests=[]
    for j,name in enumerate(ISSUE_NAMES):
        z=info[:,j]
        k,lag,f,num=ISSUE_SET[j]
        late=mask[:,j]
        good=~late.any(1)
        applied=z[:,7].astype(bool)
        timely=good&(applied if num else True)
        nonzero=z[:,4].astype(bool)
        if num:assert not np.any((z[:,5]>0.)&(z[:,2]==0.))
        reads.append(dict(method=name,n=ISSUE_N,lag=lag,scenarios=num,plan_budget_ms=50*(lag+1)if num else "",
           packets=int(late.size),missed=int(late.sum()),first=int(late[:,0].sum()),cut=int(late[:,19].sum()),
           complete=int(good.sum()),nonzero_discarded=int((nonzero&~applied).sum()),
           **{key:int(z[:,i].sum())for i,key in enumerate(ISSUE_FLAGS)if i>=2}))
        segments=[(key,ms[:,j,:,i])for i,key in enumerate(ISSUE_COSTS)]
        segments.extend([("history",prep[:,j]),("cut_work",ms[:,j,19,3])])
        if num:segments.extend([(ISSUE_FLAGS[i],z[:,i])for i in range(2)])
        for label,t in segments:
            times.append(dict(method=name,segment=label,n=int(t.size),median_ms=np.median(t),
                 p95_ms=np.quantile(t,.95),p99_ms=np.quantile(t,.99),maximum_ms=t.max(),over_50=int((t>50.).sum())))
        for b in (0,1,2):
            scores=v[:,j];flags=joint_contact(scores,v[:,b]);d=scores-v[:,b]
            cnt={h:int(s.any(1).sum())if h in ("burden","over5")else int(s.all(1).sum())for h,s in flags.items()}
            joint=flags["joint"].all(1);task=flags["task"].all(1)
            cold=joint&timely
            clean=cold&~mask[:,b].any(1)
            outcomes.append(dict(method=name,reference=ISSUE_NAMES[b],n=ISSUE_N,**cnt,
                 timely_task=int((task&timely).sum()),timely_joint=int(cold.sum()),both_on_time=int(clean.sum()),
                 large=int((clean&(d[:,:,1]<-.01).all(1)).sum()),cost=preference(scores).mean(),
                 **dict(zip(NAMES_C,scores.mean((0,1))[:16])),max_peak_N=scores[...,4].max()))
            if b==0:points.append(np.column_stack((clean,task&timely,joint,flags["burden"].any(1),good)))
    for j,k in IC_PAIRS:
        d=(v[:,j]-v[:,k]).mean(1)
        flags=points[j].astype(float)-points[k].astype(float)
        for col,key in enumerate(("on_time_vs_static","task_vs_static","joint_vs_static","burden_vs_static","complete")):
            tests.append((dict(method=ISSUE_NAMES[j],reference=ISSUE_NAMES[k],metric=key),flags[:,col]))
        for col in (0,1,3,4):
            tests.append((dict(method=ISSUE_NAMES[j],reference=ISSUE_NAMES[k],metric=NAMES_C[col]),d[:,col]))
    for meta,x in tests:
        e=student.ppf(1.-.025/len(tests),len(x)-1)*x.std(ddof=1)/np.sqrt(len(x))
        pairs.append(dict(**meta,n=len(x),delta=x.mean(),lo=x.mean()-e,hi=x.mean()+e,lower=int((x<0.).sum())))
    export(out/"timing.csv",times);export(out/"counts.csv",reads)
    export(out/"performance.csv",outcomes);export(out/"pairs.csv",pairs)
    result(dict(n=ISSUE_N,seed=ISSUE_SEED,programs=ISSUE_SET,tests=len(pairs),period_ms=50,guard_ms=ISSUE_GUARD*1000.,
        replay_error=max(r["maximum"]for r in details),different_edit=sum(r["different_edit"]for r in details),
        timed=json.loads((dep("timed")/"result.json").read_text())))

def plan():
    verify_graph("dxadvance",True)
    tasks={"timed":Task("mx_dxissueclock.py",("timed",),files=ISSUE_FILES,cpu=6)}
    for i in range(0,ISSUE_N,ISSUE_B):tasks[f"r{i}"]=Task("mx_dxissueclock.py",(i,),("timed",))
    tasks["summary"]=Task("mx_dxissueclock.py",("summary",),tuple(tasks))
    return tasks

if __name__=="__main__":
    op=sys.argv[1];out=Path(os.environ["MX_OUT"])
    if op=="timed":paced(out)
    elif op=="summary":grade_issue(out)
    else:replay_group(int(op),out)
