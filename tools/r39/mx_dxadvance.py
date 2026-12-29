"""Cost of waiting to edit a trajectory. No actual clocks in this ablation."""
from dx_future import *
L_N=96
L_CHUNK=2
L_SEED=4019461
L_ARMS=(("none",0,"plain",1),
        *(("curve_950",lag,"plain",n)for n in (1,3,9)for lag in (0,3,5)),
        ("curve_950",7,"plain",9),("curve_950",5,"small",9),("curve_950",5,"spatial",9),
        ("mean_950",5,"plain",9),("curve_700",5,"plain",9),("known",5,"plain",9))
L_CODES=tuple(f"{key}_lag{lag}_{mode}_{count}"for key,lag,mode,count in L_ARMS)
L_PAIRS=((3,1),(6,4),(9,7),(9,8),(10,9),(9,3),(9,6),(11,9),(12,9),(9,13),(9,14),(15,9))

def checked_planner():
    w,nets=read_fut()
    count=0
    with ThreadPoolExecutor(max_workers=4)as executor:
        for i in (1,7,12):
            tr=trial(L_SEED-1,i,C_DRIVER[i%4],C_MATERIALS[i%3])
            z,j=calibrate(tr)
            p,_,l,_=contact_input(tr,z,j,w,nets)
            m=estimate_law(p,l["curve_950"])
            for gap,typ,h in ((0,"plain",9),(3,"plain",3),(5,"plain",9),(5,"spatial",9)):
                x,_=advice(m,gap,typ,h)
                y,_=advice(m,gap,typ,h,executor)
                np.testing.assert_array_equal(x,y)
                if not gap:
                    f,_=screen_plan([linearise(v)for v in forecast_set(m,gap,typ,h)])
                    np.testing.assert_array_equal(x,f)
                count+=1
            plant.robot.cache_clear()
    result(dict(serial_parallel=count,old_policy=3,maximum_action_difference=0.))

def still(first,out):
    w,nets=read_fut()
    records=[]
    for i in range(first,first+L_CHUNK):
        tr=trial(L_SEED,i,C_DRIVER[i%4],C_MATERIALS[(i//4)%3])
        z,j=calibrate(tr)
        p,receipt,labels,_=contact_input(tr,z,j,w,nets)
        models={k:estimate_law(p,labels[k])for k in ("curve_950","curve_700","mean_950")}
        args=list(models["curve_950"]["inputs"]);args[1]=tr["real"][0,2:9].copy()
        models["known"]=dict(models["curve_950"],inputs=tuple(args))
        forecasts=eval_futures(tr,i,L_SEED,FUT_ORIGIN)[:3]
        values=[];details=[]
        for key,lag,mode,n in L_ARMS:
            if key=="none":action,detail=np.zeros((44,6)),np.zeros(10)
            else:action,detail=advice(models[key],lag,mode,n)
            details.append(detail);batch=[]
            for r in forecasts:
                rows=[]
                for sub in (2,4):
                    y,d=apply_horizon(r,p,receipt,action,sub)
                    if key=="none":rows.append((y,d[-1]))
                    else:rows.append(y)
                batch.append(rows)
            if key=="none":
                initial=np.array([[r[1]for r in pair]for pair in batch])
                batch=[[r[0]for r in pair]for pair in batch]
            values.append(np.array(batch))
        # Re-run the reserved prefix check on one genuine scenario for each coefficient layout.
        for a in (2,9,10,12,15):
            key,lag,mode,n=L_ARMS[a]
            test=np.zeros((44,6));test[lag:]=.00024
            _,d=apply_horizon(forecasts[0],p,receipt,test,2)
            np.testing.assert_array_equal(d[-1][:20+lag],initial[0,0,:20+lag])
        records.append(dict(v=np.stack(values),clock=np.stack(details)))
        print(i,flush=True);plant.robot.cache_clear()
    q=pack(records)
    assert all(np.isfinite(t).all()for t in q.values())
    save(out/"records.npz",**q)
    result(dict(n=L_CHUNK,first=first,checks=L_CHUNK*5,trajectories=int(np.prod(q["v"].shape[:-1]))))

def summary_l(out):
    rows=[];tests=[];pairs=[]
    chunks=[dict(np.load(dep(f"p{i}")/"records.npz"))for i in range(0,L_N,L_CHUNK)]
    y=np.concatenate([c["v"]for c in chunks])
    diag=np.concatenate([c["clock"]for c in chunks])
    assert y.shape==(L_N,len(L_ARMS),3,2,40)
    ids=np.arange(L_N)
    for title,ix in (("all",ids>=0),("novel",ids%4>=2),("spatial",ids//4%3==2)):
        data=y[ix]
        values=[];base=data[:,0]
        for a,(key,lag,mode,n)in enumerate(L_ARMS):
            v=data[:,a];d=v-base
            flags=joint_contact(v,base)
            cnt={k:int(t.any(2).sum())if k in ("burden","over5")else int(t.all(2).sum())for k,t in flags.items()}
            q=flags["joint"].all(2)
            t=diag[ix,a,-1];changed=diag[ix,a,5]>1.e-10
            assert not q[~changed].any()
            rows.append(dict(group=title,method=L_CODES[a],privileged=int(key=="known"),
                  n=len(v),conditions=int(q.size),changed=int(changed.sum()),**cnt,repeat=int(q.all(1).sum()),
                  large=int((q&(d[...,1]<-.01).all(2)).sum()),gain_N=-d[...,0].mean(),gain_slide_N=-d[...,1].mean(),
                  time_median_ms=np.median(t),time_p95_ms=np.quantile(t,.95),compute_slot_ms=50*(lag+1),
                  screen_late=int((t>50*(lag+1)).sum()),predicted_min_N=diag[ix,a,4].mean()))
            values.append(np.column_stack((q.mean(1),q.all(1),flags["task"].all(2).mean(1),
                      flags["burden"].any(2).mean(1),d[...,1].mean((1,2)))))
        for a,b in L_PAIRS:
            for j,name in enumerate(("joint","repeat","task","burden","slide_N")):
                tests.append((dict(group=title,method=L_CODES[a],reference=L_CODES[b],metric=name),(values[a]-values[b])[:,j]))
    for meta,d in tests:
        h=student.ppf(1.-.025/len(tests),len(d)-1)*d.std(ddof=1)/np.sqrt(len(d))
        pairs.append(dict(**meta,n=len(d),delta=d.mean(),lo=d.mean()-h,hi=d.mean()+h))
    export(out/"outcomes.csv",rows);export(out/"pairs.csv",pairs)
    result(dict(seed=L_SEED,n=L_N,trajectories=int(np.prod(y.shape[:-1])),arms=L_ARMS,comparisons=len(pairs),
        prefix_checks=L_N*5,planner=json.loads((dep("equivalence")/"result.json").read_text())))

def plan():
    verify_graph("dxsurfplan",True)
    jobs={"equivalence":Task("mx_dxadvance.py",("equivalence",),files=FUT_FILES)}
    for i in range(0,L_N,L_CHUNK):jobs[f"p{i}"]=Task("mx_dxadvance.py",(i,),("equivalence",))
    jobs["summary"]=Task("mx_dxadvance.py",("summary",),tuple(jobs))
    return jobs

if __name__=="__main__":
    arg=sys.argv[1];out=Path(os.environ["MX_OUT"])
    if arg=="equivalence":checked_planner()
    elif arg=="summary":summary_l(out)
    else:still(int(arg),out)
