"""Matched readout baseline, causal closed-loop response scoring and family-level uncertainty."""
from dx_touchlearn import *
from scipy.stats import t as student

METRICS_T=("force_N","approach_N","slide_N","release_N","previous_mean_N","speed_rad_s","shaft_Nm",
           "mean_forecast_N","force_peak_N","peak_current_A","peak_shaft_Nm","effect_mean_N",
           "effect_peak_A","material_interaction_N","choice_error_N","choice_regret_N","change_rate","false_pressure")
CF_SCORE=TOUCHFILES+("dx_touchscore.py","mx_dxtouchfit.py",DIR/"dxtouchfit/summary/done.json")

def contact_np(split,read_targets):
    xs=[];ys=[]
    for group in blocks(split):
        p=verify(DIR/"dxtouch"/group,False)
        with np.load(p/"legal.npz")as a:xs.append(dict(a))
        if read_targets:
            with np.load(p/"targets.npz")as a:ys.append(dict(a))
    join=lambda q:{k:np.concatenate([x[k]for x in q]).astype(float)for k in q[0]}
    return join(xs),join(ys)if ys else None

def design(d):
    # Same timestamp and stated priors as the nonlinear readout. No future columns.
    x=d["x"]
    lag=np.concatenate((x[:,:,:1],x[:,:,:-1]),axis=2)
    earlier=np.concatenate((lag[:,:,:1],lag[:,:,:-1]),axis=2)
    prior=d["prior"]
    tare=prior[:,:,:1,8:14]-x[:,:,:1,NREAD+34:NREAD+40]*PHYS_SCALE[34:40]
    measured=tare/plant.KT+x[:,:,:,12:18]*.5
    f0=np.concatenate([np.repeat(prior[:,:,:,:1],3,-1),abs(measured),abs(prior[:,:,:,8:14])],3)
    z=np.concatenate([np.ones_like(x[:,:,:,:1]),x,lag,earlier],-1)
    return z,f0

def solve_ridge(split="train"):
    assert split=="train"
    t=None
    for key in blocks(split):
        folder=verify(DIR/"dxtouch"/key,False)
        with np.load(folder/"legal.npz")as d:inputs={k:v.astype(float)for k,v in d.items()}
        with np.load(folder/"targets.npz")as h:y,post=h["y"],h["post"]
        z,f0=design(inputs)
        alpha=(z,z[:,:,MOMENTS])
        truth=(y-inputs["prior"][:,:,:,:14],(post-f0[:,:,MOMENTS,None]).reshape(*post.shape[:3],-1))
        if t is None:t=[[0.,0.,0]for _ in alpha]
        for j,(w,a)in enumerate(zip(alpha,truth)):
            w=w.reshape(-1,w.shape[-1]);a=a.reshape(-1,a.shape[-1])
            t[j][0]+=w.T@w;t[j][1]+=w.T@a;t[j][2]+=len(w)
    return [np.linalg.solve(H+n*1.e-5*np.eye(len(H)),v)for H,v,n in t]

def ridge_run(inputs,fitted):
    x,f0=design(inputs)
    pred=inputs["prior"][:,:,:,:14]+x@fitted[0]
    forecast=f0[:,:,MOMENTS,None]+(x[:,:,MOMENTS]@fitted[1]).reshape(*x.shape[:2],len(MOMENTS),3,15)
    return pred,forecast

def baseline_prediction(d,k):
    ans=d["prior"][:,:,:,:14].copy()
    if k=="admittance":return ans
    if k=="nominal":f=d["prior"][:,:,:,14]
    else:f=d["baseline"][:,:,:,(3 if k=="static"else 4 if k=="damped" else 5)]
    ans[:,:,:,:2]=f[:,:,:,None]
    return ans

@torch.no_grad()
def neural_prediction(d,k,s):
    model=load_touch(k,s)
    n,p=d["x"].shape[:2]
    x={k:torch.as_tensor(v,dtype=torch.float32).flatten(0,1)for k,v in d.items()}
    y,post,_,_=model(**x)
    # Streaming and batched causality check on full sleeves before any test scores are read.
    X={k:v[:12]for k,v in x.items()}
    h=tare=None;delta=[]
    for i in range(LC):
        packet={k:v[:,i:i+1]for k,v in X.items()}
        a,b,h,tare=model(**packet,h=h,tare=tare)
        delta.extend(((a[:,0]-y[:12,i]).abs().max(),(b[:,0]-post[:12,i]).abs().max()))
    maximum=float(torch.stack(delta).max())
    assert maximum<5.e-5
    return y.numpy().reshape(n,p,LC,14),post[:,MOMENTS].numpy().reshape(n,p,len(MOMENTS),3,15),maximum

def rms_last(x):return np.sqrt(np.mean(np.square(x).reshape(*x.shape[:2],-1),axis=2))

def force_errors(y,outcomes,pred,planned):
    err=pred-y
    # all intervals equally weighted, not positive-only event selection
    zero=y[:,:,:,0]<.05
    false=((pred[:,:,:,0]>.30)&zero).sum(2)/np.maximum(zero.sum(2),1)
    main=[rms_last(err[:,:,:,0]),rms_last(err[:,:,10:20,0]),rms_last(err[:,:,FOCUS,0]),
          rms_last(err[:,:,46:,0]),rms_last(err[:,:,:,1]),rms_last(err[:,:,:,2:8]),rms_last(err[:,:,:,8:14])]
    if planned is not None:
        d=planned-outcomes
        effect=d[:,:,:,1:]-d[:,:,:,:1]
        pairs=effect-effect[:,:1]
        goal=np.array([targets(np.arange((t+1)*50,(t+5)*50),np.zeros(3),1.)[:,3].mean()for t in MOMENTS])
        utility=abs(outcomes[...,1]-goal[:,None])
        choose=abs(planned[...,1]-goal[:,None]).argmin(-1)
        actual=np.take_along_axis(utility,choose[...,None],axis=-1)[...,0]
        main.extend([rms_last(d[...,1]),rms_last(d[...,2]),rms_last(d[...,3:9]),rms_last(d[...,9:]),
                     rms_last(effect[...,1]),rms_last(effect[...,3:9]),rms_last(pairs[...,1]),
                     actual.mean(-1),(actual-utility.min(-1)).mean(-1),(choose!=0).mean(-1)])
    else:main.extend([np.full_like(false,np.nan)]*10)
    main.append(false)
    return np.stack(main,2)

def grouped(values):
    assert values.shape[:2]==(TOUCH["check"][1],3)
    i=np.arange(len(values))
    for idx,key in enumerate(("same","new_drive","new_surface","both")):
        x=values[(i%4>=2)==bool(idx%2)]
        a=x[:,2]if idx>=2 else x[:,:2].mean(1)
        # For the two training materials interaction is stiffen versus linear. Linear vs itself omitted.
        if idx<2:a[:,13]=x[:,1,13]
        yield key,a
    for k,f in enumerate(C_DRIVER):
        a=values[i%4==k].mean(1)
        a[:,13]=values[i%4==k,1:,13].mean(1)
        yield f,a
    a=values.mean(1)
    a[:,13]=values[:,1:,13].mean(1)
    yield "all",a

def charts(methods,out):
    rows=[];tests=[]
    comparisons=(("observer_pair","raw_pair"),("observer_pair","observer"),("observer_pair","ridge"),
                 ("full","gravity"),("observer","full"),("raw_pair","raw"),("observer_pair","gravity"),
                 ("observer_pair","static"),("observer_pair","admittance"),("gravity","static"))
    for name,v in methods.items():
        for label,x in grouped(v):
            row=dict(method=name,group=label,parents=len(x))
            for k,col in enumerate(METRICS_T):
                if name in ("nominal","static","damped","balance")and k in (4,5,6):row[col]=""
                else:row[col]=float(x[:,k].mean())if np.isfinite(x[:,k]).all()else ""
            rows.append(row)
    for a,b in comparisons:
        for grp,x in grouped(methods[a]-methods[b]):
            if grp not in ("same","new_drive","new_surface","both","all"):continue
            for k in (0,2,3,5,6,7,11,14,15,17):
                if not np.isfinite(x[:,k]).all()or (b=="static"and k in (5,6)):continue
                tests.append((dict(candidate=a,base=b,group=grp,metric=METRICS_T[k]),x[:,k]))
    data=[]
    for entry,x in tests:
        m=x.mean();w=student.ppf(1.-.025/len(tests),len(x)-1)*x.std(ddof=1)/np.sqrt(len(x))
        data.append(dict(**entry,parents=len(x),difference=m,low=m-w,high=m+w,better=int(sum(x<0))))
    export(out/"accuracy.csv",rows)
    export(out/"pairs.csv",data)
    return len(data)
