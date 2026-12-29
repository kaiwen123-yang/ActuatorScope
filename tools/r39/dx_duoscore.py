"""Locked causal inference, regularized linear baselines and paired intervention scoring."""
from dx_duonet import *

LINEAR=("ridge","ridge_split")
D_REF=("physical","local","hold",*LINEAR)
ALL_D=(*D_REF,*DUO_NETS)
D_FILES=UF+("mx_dxduofit.py","dx_duoscore.py",DIR/"dxduofit/summary/done.json")
REG_GRID=(1.e-6,1.e-5,1.e-4,.001,.01)
# Define the family of primary paired tests before looking at the development-test decisions.
COMPARE_D=(("filter","plain"),("filter","bias"),("roll","filter"),("features","roll"),
          ("latent","features"),("project","latent"),("interaction","features"),("linked","project"),
          ("linked","linked_free"),("gate_roll","roll"),("gate_features","gate_roll"),
          ("gate_pair","gate_features"),("gate_linked","gate_pair"),("gate_linked","gate_free"),
          ("gate_linked","linked"),("gate_linked","plain"),("gate_linked","bias"),("gate_linked","filter"),
          ("gate_linked","ridge"),("gate_linked","ridge_split"),("gate_linked","physical"),
          ("gate_free","gate_pair"),("gate_free","ridge_split"),("gate_free","physical"),
          ("gate_pair","ridge_split"),("gate_features","ridge_split"),("gate_roll","ridge"))
FIELDS_D=("force_N","slide_N","previous_N","speed_rad_s","shaft_Nm","committed_mean_N",
          "branch_track_N","peak_N","peak_current_A","peak_shaft_Nm",
          "effect_force_N","effect_track_N","effect_current_A","interaction_N","interaction_A",
          "selected_loss","regret","change_rate","benefit_rate","harm_rate","excess_burden5",
          "guarded_loss","guarded_chosen","guarded_burden5","event_force_N","released_N","bias_N",
          "positive_wrong","gain_error","conversion_error")
PRIMARY=("force_N","shaft_Nm","committed_mean_N","effect_force_N","interaction_N","regret")

def regressors(d,kind):
    x=d["x"];p=d["prior"]
    items=[x,d["static"]/2.,d["signal"]*.25,d["tare"]*.25]
    if kind=="ridge_split":items.extend([d["split"],d["aux"].clip(-6.,6.)])
    raw=np.concatenate(items,-1)
    previous=np.concatenate((raw[:,:,:1],raw[:,:,:-1]),2)
    earlier=np.concatenate((previous[:,:,:1],previous[:,:,:-1]),2)
    z=np.concatenate([np.ones_like(x[:,:,:,:1]),raw,previous,earlier],-1)
    v=d["forecast"]
    vscale=np.reshape(v/SIG_R,(*v.shape[:3],-1)).clip(-200.,200.)
    a=np.concatenate([z,d["act"],vscale],axis=-1)
    return z,a

def fit_linear(kind,out):
    def inputs(split):
        for key in parts_d(split):
            p=verify(DIR/"dxduet"/key,False)
            with np.load(p/"legal.npz")as v:d=dict(v)
            with np.load(p/"labels.npz")as v:
                s=v["state"]-d["prior"]
                a=(v["response"]-d["forecast"]).reshape(*s.shape[:3],-1)
            yield regressors(d,kind),(s,a)
    mats=[[0.,0.,0]for _ in range(2)]
    for vectors,truth in inputs("train"):
        for j,(x,y)in enumerate(zip(vectors,truth)):
            z=x.reshape(-1,x.shape[-1]).astype(float);b=y.reshape(-1,y.shape[-1]).astype(float)
            mats[j][0]+=z.T@z;mats[j][1]+=z.T@b;mats[j][2]+=len(z)
    candidates=[[np.linalg.solve(M+n*v*np.eye(len(M)),h)for v in REG_GRID]for M,h,n in mats]
    loss=np.zeros((2,len(REG_GRID)))
    samples=0
    for vectors,truth in inputs("tune"):
        for j,(x,y)in enumerate(zip(vectors,truth)):
            z=x.reshape(-1,x.shape[-1]).astype(float);b=y.reshape(-1,y.shape[-1]).astype(float)
            scale=SIG_D if j==0 else np.tile(SIG_R,4)
            for m,w in enumerate(candidates[j]):loss[j,m]+=np.sum(np.square((z@w-b)/scale))/len(scale)
        samples+=len(z)
    pos=loss.argmin(1)
    save(out/"linear.npz",state=candidates[0][pos[0]],action=candidates[1][pos[1]])
    result(dict(name=kind,n=mats[0][2],tune_samples=samples,penalty=REG_GRID,chosen=pos.tolist(),tune=(loss/samples).tolist()))

def ridge_predict_d(x,kind,coef):
    z,r=regressors(x,kind)
    state=x["prior"]+z@coef["state"]
    branch=x["forecast"]+(r@coef["action"]).reshape(x["forecast"].shape)
    return state,branch

def fixed_prediction(x,kind):
    v=x["prior"].copy()
    q=x["forecast"].copy()
    if kind=="local":
        # Force coordinates use the one-step joint ridge solution. The propagation remains unchanged.
        v[...,0]=x["aux"][...,23]
        v[...,1]=x["aux"][...,22:24].mean(-1)
    if kind=="hold":
        q[...,0]=v[...,0,None];q[...,2]=v[...,0,None]
        q[...,1]=abs(q[...,0]-x["act"][...,[31,32,32,32]]*2.)
        q[...,3]=0.
        q[...,4:10]=abs(x["signal"])[...,None,:]
        q[...,10:16]=abs(v[...,8:14])[...,None,:]
    return v,q

@torch.no_grad()
def net_predict(x,kind,seed):
    model=get_duo(kind,seed)
    d=flatten_data(tens(x,"cpu"))
    vals=[]
    for i in range(0,len(d["x"]),64):
        z=model({k:v[i:i+64]for k,v in d.items()})
        vals.append(tuple(t.numpy()for t in z[:3]))
    s,h,y=[np.concatenate(k,0)for k in zip(*vals)]
    single=[];hidden=None
    for k in range(LEN_D):
        v=model({n:t[:18,k:k+1]for n,t in d.items()},hidden)
        hidden=v[-1]
        single.extend(abs(v[j][:,0].numpy()-base[:18,k]).max()for j,base in enumerate((s,h,y)))
    assert max(single)<1.e-4,(kind,max(single))
    # The intervention must not alter the current inferred state after training.
    a={n:t[:18]for n,t in d.items()}
    b=dict(a);b["act"]=-a["act"];b["forecast"]=a["forecast"].flip(2)
    base0=model(a);pert=model(b)
    for j in (0,1,3):torch.testing.assert_close(base0[j],pert[j],rtol=0.,atol=0.)
    shape=x["x"].shape[:3]
    return s.reshape(*shape,14),y.reshape(*shape,4,16),h.reshape(*shape,7),float(max(single))

def predict_key(k,out):
    setup(41100)
    x,_,_=load_duet("test","features")
    gaps=[]
    if k in LINEAR:
        with np.load(dep("fit_"+k)/"linear.npz")as z:s,a=ridge_predict_d(x,k,dict(z))
    elif k in D_REF:s,a=fixed_prediction(x,k)
    else:
        k,s0=k.rsplit("_",1)
        s,a,v,diff=net_predict(x,k,int(s0))
        gaps.append(diff)
    if k in D_REF:v=x["aux"][...,24:].copy()if k=="local"else np.zeros_like(x["aux"][...,24:])
    assert np.isfinite(s).all()and np.isfinite(a).all()and np.isfinite(v).all()
    save(out/"pred.npz",state=s.astype("f"),branch=a.astype("f"),theta=v.astype("f"))
    result(dict(name=k,n=len(s),stream=max(gaps,default=0.)))

def metric_loss(a,target):
    return (np.maximum(0.,a[...,1])+.045*np.maximum(0.,a[...,3])+
            .20*np.maximum(0.,a[...,2]-np.maximum(.15,target[...,None])-.12))

def pick_and_check(pred,truth,target):
    costs=metric_loss(pred,target);true=metric_loss(truth,target)
    sel=costs.argmin(-1)
    def evaluate(idx):
        actual=np.take_along_axis(true,idx[...,None],axis=-1)[...,0]
        load=np.take_along_axis(truth[...,4:],idx[...,None,None],axis=-2)[...,0,:]
        large=(load>1.05*truth[...,0,4:]+1.e-7).any(-1)
        return actual,large
    chosen,high=evaluate(sel)
    local_pass=(pred[...,4:]<=pred[...,:1,4:]+1.e-7).all(-1)&(pred[...,2]<=pred[...,:1,2]+1.e-7)
    safe=np.where(local_pass,costs,np.inf).argmin(-1)
    extras,burden=evaluate(safe)
    delta=chosen-true[...,0]
    return [x.mean(-1)for x in (chosen,chosen-true.min(-1),sel!=0,delta<-1.e-5,delta>1.e-5,high,
                                  extras,safe!=0,burden)]

def rfinal(v):
    return np.sqrt(np.square(v).reshape(*v.shape[:2],-1).mean(-1))

def measure_d(s,a,v,t,tags,target):
    diff=s-t["state"];y=a-t["response"]
    action=y[:,:, :,2:]-y[:,:, :,1:2]
    cross=action-action[:,:1]
    onset=tags[...,1].copy();onset[tags[...,0]==CASES_D.index("missing")]=0
    after=np.arange(LEN_D)>=onset[...,None]
    f=diff[...,0]
    e=np.sqrt((f*f*after).sum(-1)/np.maximum(1,after.sum(-1)))
    wrong=((s[...,0]>.30)&(t["state"][...,0]<.05)).sum(2)/np.maximum((t["state"][...,0]<.05).sum(2),1)
    u=v-t["theta"]
    scores=[rfinal(x)for x in (f,f[:,:,FOCUS],diff[...,1],diff[...,2:8],diff[...,8:14],y[...,0,0],
               y[...,1:,1],y[...,1:,2],y[...,1:,4:10],y[...,1:,10:16],
               action[...,0],action[...,1],action[...,4:10],cross[...,0],cross[...,4:10])]
    scores.extend(pick_and_check(a[...,1:,:],t["response"][...,1:,:],target))
    scores.extend([e,rfinal(f[:,:,54:]),f.mean(-1),wrong,rfinal(u[...,0]),rfinal(u[...,1:])])
    assert len(scores)==len(FIELDS_D)
    return np.stack(scores,-1)

def partitions(v):
    names=CASES_D
    for i,k in enumerate(names):yield k,v[:,i]
    yield "all",v.mean(1)
    yield "nonbase",v[:,1:].mean(1)
    yield "electrical",v[:,[2,3]].mean(1)
    ids=np.arange(len(v))
    yield "familiar_drive",v[ids%4<2].mean(1)
    yield "new_drive",v[ids%4>=2].mean(1)
    yield "spatial",v[(ids//4)%2==1].mean(1)
    yield "simultaneous",v[(ids%4>=2)&((ids//4)%2==1)].mean(1)

def recorded_metrics(kind,s):
    row=dict(zip(FIELDS_D,s))
    if kind not in ("local",*USE_LATENT):
        row["gain_error"]=row["conversion_error"]=""
    return row

def summarize_d(out):
    x,truth,tags=load_duet("test")
    assert np.array_equal(tags[:,:,0],np.broadcast_to(np.arange(len(CASES_D)),tags.shape[:2]))
    target=2.*x["act"][...,32]
    del x
    gt={k:y.astype(float)for k,y in truth.items()}
    scores={};seeds=[];metrics=[];gaps=[]
    for kind in ALL_D:
        raw=[]
        for seed in (0,)if kind in D_REF else PSEED:
            job=kind if not seed else f"{kind}_{seed}"
            p=dep(job)
            with np.load(p/"pred.npz")as v:
                s,a,t=[v[k].astype(float)for k in ("state","branch","theta")]
            b=measure_d(s,a,t,gt,tags,target)
            gaps.append(json.loads((p/"result.json").read_text())["stream"])
            assert np.isfinite(b).all()
            raw.append(b)
            seeds.append(dict(method=kind,seed=seed,n=len(b),**recorded_metrics(kind,b.mean((0,1)))))
        scores[kind]=np.mean(raw,0)
        for section,val in partitions(scores[kind]):
            metrics.append(dict(method=kind,group=section,n=len(val),**recorded_metrics(kind,val.mean(0))))
    pairs=[];intervals=[]
    for kind,base in COMPARE_D:
        for section,val in partitions(scores[kind]-scores[base]):
            if section not in ("all","nonbase","servo","electrical","missing","mixture","varying","simultaneous"):continue
            for label in PRIMARY:
                if label=="interaction_N"and section=="all":continue
                d=val[:,FIELDS_D.index(label)]
                pairs.append((dict(method=kind,base=base,group=section,measure=label),d))
    for meta,d in pairs:
        pad=student.ppf(1.-.025/len(pairs),len(d)-1)*d.std(ddof=1)/np.sqrt(len(d))
        intervals.append(dict(**meta,n=len(d),delta=d.mean(),lo=d.mean()-pad,hi=d.mean()+pad,better=int((d<0.).sum())))
    true=metric_loss(gt["response"][...,1:,:],target)
    oracle=[]
    for section,val in partitions(np.stack([true[...,0].mean(-1),true.min(-1).mean(-1),
                      (true.argmin(-1)!=0).mean(-1),(true[...,0]-true.min(-1)>.005).mean(-1)],-1)):
        a,b,c,d=val.mean(0)
        oracle.append(dict(group=section,n=len(val),unchanged=a,ideal=b,opportunity=a-b,preference=c,useful=d))
    save(out/"parents.npz",**scores)
    export(out/"metrics.csv",metrics);export(out/"seeds.csv",seeds)
    export(out/"contrasts.csv",intervals);export(out/"oracle.csv",oracle)
    result(dict(seed=DATA_D["test"][0],n=len(tags),conditions=int(np.prod(tags.shape[:2])),cases=CASES_D,
         methods=ALL_D,seeds=PSEED,stream=max(gaps),decisions=int(true[...,0].size),contrasts=len(pairs),
         linear=[json.loads((dep("fit_"+k)/"result.json").read_text())for k in LINEAR]))
