"""Paired virtual-observer checks. The applied commands and received data are frozen across solvers."""
from dx_quickobs import *
from dx_duet import perturbation,World,LEN_D,proposals,action_input,predict_branches
QC_N=48
QC_B=4
QC_SEED=4019260
QC_CASES=("steady","servo","meter","varying")
QC_MODES=("original","local","coarse")
QC_FIELDS=("force_delta_N","prior_delta_N","speed_delta_rad_s","shaft_delta_Nm","split_max",
          "forecast_delta_N","action_changed","end_to_end_ms","thread_ms","error_N","signal_ms")
def same_inputs(seed,i,kind,nets):
    tr=trial(seed,i,C_DRIVER[i%4],C_MATERIALS[(i//4)%3])
    z,j=calibrate(tr);ref=tr["ref"]
    c=perturbation(tr,seed,i,kind,"test")
    env=World(tr,c)
    sign=float(np.random.default_rng([seed,i,381]).choice([-1.,1.]))
    y=env.sensed(0)
    begin=time.perf_counter()
    rebuilt=native_context(tr["d"],tr["geo"],tr["tape"][-1],y,sign)
    elapsed=(time.perf_counter()-begin)*1.e3
    referr=max(abs(rebuilt[k]-ref[k]).max()for k in ("base","qr","axis","map"))
    assert referr<1.e-9
    view=dict(geo=tr["geo"],ref=ref,tape=tr["tape"])
    observers=[SplitObserver(view,z,j),LocalObserver(view,z,j),LocalObserver(view,z,j,.018,4,1)]
    num=abs(anchor(observers[1].filter.obs.device.table[:6])-observers[1].filter.obs.device.table).max()
    kernels=[CachedReadout("gate_features",nets)for _ in range(3)]
    low=Delayed(view,z,j,"static",None,BASE_GAINS)
    stats=[]
    try:
        for k in range(LEN_D):
            y=env.sensed(k)
            prior=low.last;I=low.integral
            u,_,_=low.act(k,y)
            options=proposals(ref,k,u,low.committed)
            arr=[]
            for n in range(3):
                obs=observers[n];h=kernels[n]
                t0=time.perf_counter();c0=time.thread_time()
                v=obs.read(k,y,prior,I)
                d=make_observation(v,ref,y)
                end=time.perf_counter()
                d["act"]=action_input(ref,y,prior,k,u,options)
                d["forecast"]=predict_branches(obs,v,ref,k,u,options)
                a,response,_=h.forward(d)
                cost=time.thread_time()-c0
                duration=time.perf_counter()-t0
                target=2.*d["act"][32]
                price=np.maximum(0.,response[1:,1])+.045*np.maximum(0.,response[1:,3])+.2*np.maximum(0.,response[1:,2]-max(.15,target)-.12)
                ix=int(np.argmin(price))
                if n==0:state=a;previous=v;forecast=response;choice=ix
                arr.append([a[0]-state[0],v["base"][0]-previous["base"][0],rms(a[2:8]-state[2:8]),
                   rms(a[8:14]-state[8:14]),abs(d["split"]-previous["split"]).max(),rms(response[:,0]-forecast[:,0]),
                   float(ix!=choice),1000.*duration,1000.*cost,a[0],1000.*(end-t0)])
            step=env.advance(k,u)
            values=np.array(arr)
            values[:,9]-=step[0,50]
            stats.append(values)
    finally:env.reset_parameters()
    return np.stack(stats),np.r_[referr,elapsed,num,observers[1].filter.obs.device.changes,observers[2].filter.obs.device.changes]
def run_qc(i,out):
    models=cache_models(verify(DIR/"dxcache/weights"))["gate_features"]
    quick_lib()
    detail=[];meta=[]
    for j in range(i,i+QC_B):
        for kind in QC_CASES:
            a,h=same_inputs(QC_SEED,j,kind,models);detail.append(a);meta.append(h)
        print(j,flush=True)
        plant.robot.cache_clear()
    data=np.stack(detail)
    assert np.isfinite(data).all()and np.isfinite(meta).all()
    save(out/"quality.npz",q=data,meta=meta)
    result(dict(first=i,n=QC_B,rows=len(data)*LEN_D))

def finish_qc(out):
    records=[dict(np.load(dep(f"p{i}")/"quality.npz"))for i in range(0,QC_N,QC_B)]
    data=np.concatenate([r["q"]for r in records]).reshape(QC_N,len(QC_CASES),LEN_D,len(QC_MODES),len(QC_FIELDS))
    meta=np.concatenate([r["meta"]for r in records])
    rows=[]
    for j,k in enumerate(QC_MODES):
        for g,label in enumerate((*QC_CASES,"all")):
            x=data[...,j,:]if label=="all"else data[:,g,:,j,:]
            rows.append(dict(estimator=k,group=label,n=QC_N,packets=x[...,0].size,
                  force_difference=rms(x[...,0]),force_max=abs(x[...,0]).max(),prior_difference=rms(x[...,1]),
                  speed_difference=rms(x[...,2]),shaft_difference=rms(x[...,3]),maximum_split=abs(x[...,4]).max(),
                  forecast_difference=rms(x[...,5]),action_mismatch=int(x[...,6].sum()),force_RMS_N=rms(x[...,9]),
                  median_ms=np.median(x[...,7]),p99_ms=np.quantile(x[...,7],.99),wall_max_ms=x[...,7].max(),
                  median_thread_ms=np.median(x[...,8]),thread_p99_ms=np.quantile(x[...,8],.99),
                  median_state_only_ms=np.median(x[...,10])))
    export(out/"accuracy.csv",rows)
    result(dict(n=QC_N,root=QC_SEED,cases=QC_CASES,solvers=QC_MODES,ref_max=float(meta[:,0].max()),
       ref_median_ms=float(np.median(meta[:,1])),ref_slowest_ms=float(meta[:,1].max()),
       coefficient_max=float(meta[:,2].max()),mean_anchor_rebuilds=meta[:,3:].mean(0).tolist()))
def plan():
    verify_graph("dxcache",True)
    jobs={f"p{i}":Task("mx_dxquickcheck.py",(i,),files=QO_FILES)for i in range(0,QC_N,QC_B)}
    jobs["summary"]=Task("mx_dxquickcheck.py",("summary",),tuple(jobs))
    return jobs

if __name__=="__main__":
    k=sys.argv[1];out=Path(os.environ["MX_OUT"])
    if k=="summary":finish_qc(out)
    else:run_qc(int(k),out)
