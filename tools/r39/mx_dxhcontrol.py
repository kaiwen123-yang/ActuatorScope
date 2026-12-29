"""First action time, uncertainty, model privilege and dynamic six-joint trajectory corrections."""
from dx_conserve import *
H_N=96
H_SEED=4019104
H_BLOCK=2
H_CONTROLS=("unchanged","true_linear","true_cone","blind_noise","static","local","attention_linear",
            "attention","reserve","readouts","sensors","all")
H_F=PLAN_FILES+(DIR/"dxhcheck/summary/done.json",)

def simulate_h(tr,z,j,first,w,seed,index):
    packet,actual=initialize_h(tr,z,j,first,w)
    n=LC-first
    store={}
    noises=np.random.default_rng([seed,7730]).normal(size=(n,12))*NOISE
    def record(name):
        if name in store:return store[name]
        start=time.perf_counter()
        if name in ("privileged","blind_noise"):
            model=privileged_model(tr,packet,actual,use_noise=name=="privileged")
        else:
            request="attention"if name in ("jitter_plus","jitter_minus")else name
            a=noises if name=="jitter_plus"else -noises if name=="jitter_minus"else None
            model=informed_model(packet,request,a)
        item=solve_frame(model)
        item["cpu_ms"]=(time.perf_counter()-start)*1.e3
        store[name]=item
        return item
    options={"true_linear":("privileged",),"true_cone":("privileged",),
      "blind_noise":("blind_noise",),"static":("static",),"local":("local",),
      "attention_linear":("attention",),"attention":("attention",),"reserve":("attention",),
      "readouts":SENSORS,"sensors":("attention","jitter_plus","jitter_minus"),
      "all":(*SENSORS,"jitter_plus","jitter_minus")}
    result0=[];stats=[];selected=[]
    for k in H_CONTROLS:
        if k=="unchanged":
            u=np.zeros((n,6));h=np.zeros(7);prepare=time0=0.
        else:
            refs=[record(label)for label in options[k]]
            prepare=sum(q["cpu_ms"]for q in refs)
            tick=time.perf_counter()
            u,h=action_horizon(refs,"linear"if k.endswith("linear")else"cone",
                               reserve=.17 if k=="reserve"else .04)
            time0=(time.perf_counter()-tick)*1.e3
        realized=[]
        for sub in (2,4):
            s,truth=apply_horizon(tr,packet,actual,u,sub)
            if k=="unchanged"and sub==2:past=truth[-1][:first]
            np.testing.assert_array_equal(past,truth[-1][:first])
            realized.append(s)
        result0.append(realized)
        stats.append(np.r_[h,prepare,time0])
        selected.append(np.pad(u,((first,0),(0,0))))
    z=np.stack(result0)
    return z.transpose(1,0,2),np.stack(stats),np.stack(selected)

def perform(first,out):
    weights=cache_models(verify(DIR/"dxcache/weights"))["gate_features"]
    values=[];stats=[];edits=[]
    for i in range(first,first+H_BLOCK):
        tr=trial(H_SEED,i,C_DRIVER[i%4],C_MATERIALS[(i//4)%3])
        z,j=calibrate(tr)
        for start in STARTS:
            y,h,u=simulate_h(tr,z,j,start,weights,H_SEED,i)
            values.append(y);stats.append(h);edits.append(u)
            print(i,start,flush=True)
        plant.robot.cache_clear()
    shape=(H_BLOCK,len(STARTS));y=np.array(values).reshape(*shape,2,len(H_CONTROLS),40)
    h=np.array(stats).reshape(*shape,len(H_CONTROLS),9)
    u=np.array(edits).reshape(*shape,len(H_CONTROLS),LC,6)
    assert np.isfinite(y).all()and np.isfinite(h).all()and np.isfinite(u).all()
    save(out/"cases.npz",y=y,info=h,edits=u)
    result(dict(first=first,n=H_BLOCK,count=int(np.prod(y.shape[:-1]))))

def finish_c(out):
    blocks=[dict(np.load(dep(f"p{i}")/"cases.npz"))for i in range(0,H_N,H_BLOCK)]
    y=np.concatenate([q["y"]for q in blocks]);h=np.concatenate([q["info"]for q in blocks])
    rows=[];efficiency=[];tests=[]
    for j,start in enumerate(STARTS):
        b=y[:,j,:,0]
        for k,m in enumerate(H_CONTROLS):
            z=y[:,j,:,k]
            delta=b-z
            indicators=joint_contact(z,b)
            success=indicators["joint"].all(1)
            taken=h[:,j,k,-3]>1.e-10
            a=h[:,j,k]
            stats={q:int(v.any(1).sum())if q in ("burden","over5")else int(v.all(1).sum())for q,v in indicators.items()}
            rows.append(dict(start=50*start,method=m,n=len(z),changed=int(taken.sum()),**stats,
                       full_gt_005=int((success&(delta[:,:,0]>.005).all(1)).sum()),
                       slide_gt_010=int((success&(delta[:,:,1]>.01).all(1)).sum()),
                       gain_whole_N=delta[:,:,0].mean(),gain_slide_N=delta[:,:,1].mean(),xy_gain_mm=delta[:,:,3].mean(),
                       success_gain_N=(delta[success,:,1].mean()if success.any()else ""),
                       max_shaft_increase=(-delta[:,:,34:40]).max(),max_current_increase=(-delta[:,:,28:34]).max(),
                       worst_peak_N=z[...,4].max(),max_perturbation_rad=a[:,6].max(),
                       mean_count=a[:,1].mean(),mean_iterations=a[:,2].mean()))
            work=a[:,7]+a[:,8]
            efficiency.append(dict(start=50*start,method=m,n=len(z),
                   sum_planning_ms_median=np.median(work),ms_p95=np.quantile(work,.95),
                   solve_ms_median=np.median(a[:,8]),linearization_ms_median=np.median(a[:,7]),
                   exceeding_50=int((work>50.).sum())))
    for m,v in (("true_cone","true_linear"),("blind_noise","true_cone"),("attention","blind_noise"),
                ("attention","static"),("attention","local"),("attention","attention_linear"),
                ("reserve","attention"),("readouts","attention"),("sensors","attention"),("all","attention")):
        for j,start in enumerate(STARTS):
            a,c=(y[:,j,:,H_CONTROLS.index(name)]for name in (m,v));b=y[:,j,:,0]
            ia,ic=joint_contact(a,b),joint_contact(c,b)
            diffs=[(a-c)[:,:,i].mean(1)for i in (0,1,3)]
            diffs.extend([ia["joint"].all(1)*1.-ic["joint"].all(1),ia["burden"].any(1)*1.-ic["burden"].any(1)])
            for k,t in zip(("force_N","slide_N","xy_slide_mm","joint","burden"),diffs):
                tests.append((dict(start=50*start,method=m,comparison=v,metric=k),t))
    records=[]
    for code,d in tests:
        pad=student.ppf(1.-.025/len(tests),len(d)-1)*d.std(ddof=1)/np.sqrt(len(d))
        records.append(dict(**code,n=len(d),delta=d.mean(),lo=d.mean()-pad,hi=d.mean()+pad))
    export(out/"actual.csv",rows)
    export(out/"cost.csv",efficiency)
    export(out/"pairs.csv",records)
    result(dict(seed=H_SEED,n=H_N,starts=STARTS,methods=H_CONTROLS,comparisons=len(tests),
           trials=int(np.prod(y.shape[:-1]))))
def plan():
    verify_graph("dxhcheck",True)
    jobs={f"p{i}":Task("mx_dxhcontrol.py",(i,),files=H_F)for i in range(0,H_N,H_BLOCK)}
    jobs["summary"]=Task("mx_dxhcontrol.py",("summary",),tuple(jobs))
    return jobs
if __name__=="__main__":
    out=Path(os.environ["MX_OUT"]);op=sys.argv[1]
    if op=="summary":finish_c(out)
    else:perform(int(op),out)
