"""A (post-change information), B (frozen causal state and force) and C (branch control) in one stream."""
from dx_banked import *
BANK_PAIRS=((5,4),(7,6),(7,5),(6,4),(5,3),(4,3),(5,0),(7,0),(3,0),(5,1),(5,2),(7,2))

def test_bank(models):
    clear=np.zeros(LC,dtype=bool);early=np.arange(LC)==7
    gap=[];fallback=[]
    sample=sw_sample(BANK_SEED-1,4)
    tr,z,j,sign=sample
    m,prefix=preview_input(tr,z,j,models[0])
    for key in ("reserved","local","positive","common"):
        trace=bank_trial(sample,models,key,1,replay=(clear,True))
        action=joint_plan(m,models[1],"effects_robust")[0]if key=="common"else np.zeros((44,6))
        a,q,cmd,h=execute_b(tr,z,j,models[0],-.16,action,key,2)
        gap.append(float(abs(trace["cmd"]-cmd).max()))
    for k in ("mask","read","pulse_mask","pulse_read"):
        q=bank_trial(sample,models,k,1,replay=(clear,False))
        r=bank_trial(sample,models,k,1,replay=(early,True))
        assert not q["proposal"][5]and not r["proposal"][5]
        fallback.append(q["cmd"])
    np.testing.assert_array_equal(fallback[0],fallback[1])
    np.testing.assert_array_equal(fallback[2],fallback[3])
    assert max(gap)<1.e-7
    return dict(startup_variants=4,discard_checks=8,maximum_command_gap=max(gap))

def mechanism(i):return i//12%3

def recorded(out):
    models=bank_models()
    result0=test_bank(models)
    rng=np.random.default_rng([BANK_SEED,739])
    chunk=[]
    with ThreadPoolExecutor(max_workers=1)as worker,ThreadPoolExecutor(max_workers=3)as pool:
        worker.submit(int,0).result();list(pool.map(int,range(3)))
        for i in range(BANK_N):
            sample=sw_sample(BANK_SEED,i)
            tests=[None]*len(BANK_METHODS)
            for j in rng.permutation(len(tests)):
                q=bank_trial(sample,models,BANK_METHODS[j],mechanism(i),worker,pool)
                np.testing.assert_array_equal(q["mask"],q["ms"][:,0]>50.)
                tests[j]=q
            chunk.append(pack(tests));plant.robot.cache_clear()
            if not (i+1)%BANK_BLOCK:
                values=pack(chunk);chunk=[]
                save(out/f"part{i+1-BANK_BLOCK}.npz",**values)
                print(i,values["mask"].sum((0,2)),values["proposal"][:,:,5].sum(0).astype(int),flush=True)
    result(dict(seed=BANK_SEED,n=BANK_N,methods=BANK_METHODS,pilot=result0))

def evaluate_block(first,out):
    initial=dict(np.load(dep("timed")/f"part{first}.npz"))
    models=bank_models();clear=np.zeros(LC,dtype=bool)
    gaps=[];batch=[];same=0;different=0
    for j in range(BANK_BLOCK):
        i=first+j;sample=sw_sample(BANK_SEED,i);d=mechanism(i)
        trials=[];proposals=[];prefix=[]
        for h,key in enumerate(BANK_METHODS):
            mask=initial["mask"][j,h];arrival=bool(initial["proposal"][j,h,2])
            actual=[];unpaced=[];info=[];cmd=[]
            for sub in (2,4):
                x=bank_trial(sample,models,key,d,replay=(mask,arrival),sub=sub)
                if sub==2:
                    error=max(abs(x["y"]-initial["y"][j,h]).max(),abs(x["cmd"]-initial["cmd"][j,h]).max())
                    gaps.append(float(error))
                    assert error<1.e-7,(i,key,error)
                    np.testing.assert_array_equal(x["proposal"][3:],initial["proposal"][j,h,3:])
                    chosen=x["proposal"][5]
                else:different+=int(x["proposal"][5]!=chosen)
                ideal=x if not mask.any()and (arrival or h<3)else bank_trial(sample,models,key,d,replay=(clear,True),sub=sub)
                actual.append(x["y"]);unpaced.append(ideal["y"]);info.append(ideal["proposal"]);cmd.append(ideal["cmd"][:25])
            prefix.append(cmd);proposals.append(info);trials.append([actual,unpaced])
        for left,right in ((4,5),(6,7)):
            np.testing.assert_array_equal(prefix[left],prefix[right])
            np.testing.assert_array_equal(np.stack(proposals[left])[:,8],np.stack(proposals[right])[:,8])
            same+=2
        batch.append(dict(y=np.array(trials),free=np.array(proposals)))
        print(i,flush=True);plant.robot.cache_clear()
    values=pack(batch)
    assert np.isfinite(values["y"]).all()
    save(out/"verification.npz",**values)
    result(dict(first=first,max_replay=max(gaps),prefix_checks=same,edit_disagreements=different))

def audit_bank(out):
    starts=range(0,BANK_N,BANK_BLOCK)
    actual=[dict(np.load(dep("timed")/f"part{i}.npz"))for i in starts]
    checks=[dict(np.load(dep(f"v{i}")/"verification.npz"))for i in starts]
    receipts=[json.loads((dep(f"v{i}")/"result.json").read_text())for i in starts]
    join=lambda f,k:np.concatenate([q[k]for q in f])
    mask=join(actual,"mask");clock=join(actual,"ms");status=join(actual,"proposal");history=join(actual,"prep_ms")
    scores=join(checks,"y");ideal=join(checks,"free")
    assert scores.shape==(BANK_N,len(BANK_METHODS),2,2,41)
    truth=np.array([mechanism(i)for i in range(BANK_N)])
    rows=[];times=[];outcomes=[];tests=[];pairs=[];main=[]
    for j,key in enumerate(BANK_METHODS):
        scheduled=j>=3
        z=status[:,j];valid=~mask[:,j].any(1)
        correct=(z[:,8]==truth)
        early=(z[:,2]>0.)
        applied=z[:,5]>0.
        clean=valid&applied if scheduled else valid
        if scheduled:assert not (applied&~early).any()
        rows.append(dict(method=key,n=BANK_N,packets=int(mask[:,j].size),late=int(mask[:,j].sum()),complete=int(valid.sum()),
               correct=int(correct.sum()),false_alarm=int(((truth==0)&~correct).sum()),
               changed_choice=int(z[:,10].sum()),changed_unpaced=int(ideal[:,j,:,10].all(1).sum()),
               **{a:int(z[:,k].sum())for k,a in enumerate(BANK_OP)if 2<=k<8}))
        periods=[(k,clock[:,j,:,n])for n,k in enumerate(BANK_CLOCK)]
        periods.extend([("history",history[:,j]),("cut",clock[:,j,19,3]),("decision",clock[:,j,24,3])])
        if scheduled:periods.extend([("solver",z[:,0]),("from_cut",z[:,1])])
        for name,u in periods:
            times.append(dict(method=key,segment=name,n=int(u.size),median=np.median(u),p95=np.quantile(u,.95),
                     p99=np.quantile(u,.99),maximum=u.max(),over50=int((u>50.).sum()),over300=int((u>300.).sum())))
        for timeline,title in enumerate(("timed","unpaced")):
            a=scores[:,j,timeline]
            for b in (0,1,2,4,6):
                ref=scores[:,b,timeline];d=a-ref
                flags=joint_contact(a[...,:40],ref[...,:40])
                cnt={k:int(t.any(1).sum())if k in ("over5","burden")else int(t.all(1).sum())for k,t in flags.items()}
                q=flags["joint"].all(1);task=flags["task"].all(1)
                good=clean&~mask[:,b].any(1)if not timeline else np.ones(len(a),bool)
                if not timeline and b==0:main.append(np.column_stack((task&good,q&good,flags["burden"].any(1),valid,correct)))
                outcomes.append(dict(timeline=title,method=key,reference=BANK_METHODS[b],n=len(a),**cnt,
                    accepted_task=int((task&good).sum())if not timeline else "",
                    accepted_joint=int((q&good).sum())if not timeline else "",
                    above01=int((q&good&(d[...,1]<-.01).all(1)).sum()),
                    force_N=a[...,0].mean(),slide_N=a[...,1].mean(),position_mm=a[...,3].mean(),
                    peak_N=a[...,4].mean(),instant_N=a[...,40].mean(),cost=preference(a[...,:40]).mean(),
                    max_extra_A=d[...,28:34].max(),max_extra_Nm=d[...,34:40].max()))
    for j,k in BANK_PAIRS:
        desc=dict(method=BANK_METHODS[j],reference=BANK_METHODS[k])
        for t,key in enumerate(("task_vs_reserved","joint_vs_reserved","burden_vs_reserved","complete","identified")):
            tests.append((dict(**desc,metric=key),main[j][:,t].astype(float)-main[k][:,t].astype(float)))
        for t,prefix in enumerate(("timed","unpaced")):
            for c,tag in ((0,"force_N"),(1,"slide_N"),(3,"position_mm"),(4,"peak_N")):
                tests.append((dict(**desc,metric=prefix+"_"+tag),(scores[:,j,t,:,c]-scores[:,k,t,:,c]).mean(-1)))
    for code,d in tests:
        e=student.ppf(1.-.025/len(tests),len(d)-1)*d.std(ddof=1)/np.sqrt(len(d))
        pairs.append(dict(**code,n=len(d),delta=d.mean(),lo=d.mean()-e,hi=d.mean()+e,lower=int((d<0.).sum())))
    export(out/"timing.csv",times);export(out/"counts.csv",rows)
    export(out/"results.csv",outcomes);export(out/"pairs.csv",pairs)
    result(dict(n=BANK_N,seed=BANK_SEED,methods=BANK_METHODS,period_ms=50,guard_ms=GUARD_SEC*1000.,
           groups=np.bincount(truth).tolist(),tests=len(tests),max_replay=max(v["max_replay"]for v in receipts),
           verified_prefix=sum(v["prefix_checks"]for v in receipts),disagreements=sum(v["edit_disagreements"]for v in receipts),
           timed=json.loads((dep("timed")/"result.json").read_text())))

def plan():
    verify_graph("dxswitch",True)
    jobs={"timed":Task("mx_dxbankclock.py",("timed",),files=BANK_FILES,cpu=5)}
    for i in range(0,BANK_N,BANK_BLOCK):jobs[f"v{i}"]=Task("mx_dxbankclock.py",(i,),("timed",))
    jobs["summary"]=Task("mx_dxbankclock.py",("summary",),tuple(jobs))
    return jobs
if __name__=="__main__":
    op=sys.argv[1];out=Path(os.environ["MX_OUT"])
    if op=="timed":recorded(out)
    elif op=="summary":audit_bank(out)
    else:evaluate_block(int(op),out)
