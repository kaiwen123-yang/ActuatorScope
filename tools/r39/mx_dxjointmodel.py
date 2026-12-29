"""Cross anticipated drive changes and feedback-law models in a single causal B/C controller."""
from dx_jointmodel import *
JOINT_BLOCK=2
PRED_FIELDS=("tracking_N","slide_N","path_mm","peak_N","current_A","shaft_Nm")
J_CHANGE=("pulse","plans")
J_COMPS=("effects","level","virtual")
J_WORLDS=("reserved","adaptive","local","positive")
J_SELECT=tuple("select_"+k for k in SUR_NAMES)
J_LABEL=JOINT_ARMS+J_SELECT
J_PAIRS=(("effects","level"),("effects","static"),("effects_robust","level_robust"),
         ("effects_robust","static_robust"),("effects_robust","effects"),
         ("select_effects","select_level"),("select_effects","select_static"),("select_effects","effects_robust"))

def deploy_choice(pred):
    # Only the three forecast worlds, their action outcomes and the no-edit branch are available.
    r=pred[:,:,:8]
    delta=r-r[:,:,:1]
    ok=(delta[...,:2]<-DRY).all(3)&(delta[...,2:]<=DRY).all(3)
    valid=ok.all(1);valid[:,0]=True
    score=delta[...,1].mean(1)
    return np.argmin(np.where(valid,score,np.inf),axis=1)

def run_config(start,out):
    setup(41800);models=load_live_bs();funcs=control_functions()
    data=[]
    for i in range(start,start+JOINT_BLOCK):
        d=run_joint(JOINT_SEED,i,models,funcs)
        d["selection"]=deploy_choice(d["pred"])
        data.append(d);print(i,int(d["runs"]),d["selection"],flush=True)
    a=pack(data)
    assert all(np.isfinite(x).all()for x in a.values())
    save(out/"measurement.npz",**a)
    result(dict(first=start,executed=int(a["runs"].sum()),checks=int(a["checks"].sum())))

def model_effects(pred,truth):
    # Predictions evaluated on identical candidate menus, not on a model's own elected move alone.
    rows=[];tests=[];pairs=[]
    error=pred-truth.mean(1)[:,None]
    act=error-error[:,:,:,:1]
    interaction=act[:,:,1:]-act[:,:,:1]
    for key,which in (("plans",slice(1,8)),("pulse",slice(8,9))):
        for tag,raw in (("effect",act),("interaction",interaction)):
            for label,h in zip(PRED_FIELDS,(0,1,3,4,slice(18,24),slice(24,30))):
                q=raw[:,:,:,which,h].reshape(len(raw),len(SUR_NAMES),-1)
                trial=np.sqrt(np.mean(q*q,axis=2))
                meta=dict(actions=key,comparison=tag,metric=label,n=len(raw))
                rows.append(dict(**meta,**dict(zip(SUR_NAMES,trial.mean(0)))))
                for k in range(3):
                    tests.append((dict(**meta,reference=SUR_NAMES[k]),trial[:,3]-trial[:,k]))
    return rows,tests

def summarize_joint(out):
    packs=[dict(np.load(dep("p"+str(i))/"measurement.npz"))for i in range(0,JOINT_N,JOINT_BLOCK)]
    merge=lambda key:np.concatenate([q[key]for q in packs])
    v=merge("score").transpose(0,2,1,3,4)
    choice=merge("selection")
    pred=merge("pred")
    diag=merge("diag")
    actual=merge("actual")
    assert actual.shape==(JOINT_N,2,3,9,31)and pred.shape==(JOINT_N,4,3,9,31)
    np.testing.assert_array_equal(choice,np.stack([deploy_choice(p)for p in pred]))
    chosen=np.stack([np.take(v[i],choice[i],axis=2)for i in range(JOINT_N)])
    data=np.concatenate([v,chosen],axis=3)
    assert data.shape==(JOINT_N,3,2,len(J_LABEL),41)
    rows=[];summary=[];comparisons=[];upper=[];selection=[]
    for j,key in enumerate(J_SELECT):
        counts=np.bincount(choice[:,j],minlength=8)
        selection.append(dict(method=key,n=len(data),**dict(zip(JOINT_ARMS[:8],counts.tolist()))))
    for j,key in enumerate(JOINT_PLAN):
        z=diag[:,j]
        summary.append(dict(method=key,n=len(data),nonzero=int((z[:,5]>1.e-10).sum()),
            mean_max_rad=z[:,5].mean(),mean_expected_min_N=z[:,4].mean(),
            median_ms=np.median(z[:,-1]),p95_ms=np.quantile(z[:,-1],.95),over300=int((z[:,-1]>300.).sum())))
    for group,subset in (("all",data),*((k,data[:,i:i+1])for i,k in enumerate(JOINT_STATES))):
        for ref in J_WORLDS:
            baseline=subset[:,:,:,J_LABEL.index(ref),:40]
            stat={};menu=[];good=[]
            for j,k in enumerate(J_LABEL):
                a=subset[:,:,:,j,:40];flags=joint_contact(a,baseline);d=a-baseline
                ok=flags["joint"].all(2)
                passed={key:int(t.any(2).sum())if key in ("burden","over5")else int(t.all(2).sum())for key,t in flags.items()}
                rows.append(dict(group=group,method=k,reference=ref,n=len(subset),conditions=int(ok.size),**passed,
                        all_three=int(ok.all(1).sum())if group=="all"else "",
                        above01=int((ok&(d[...,1]<-.01).all(2)).sum()),
                        force_N=a[...,0].mean(),slide_N=a[...,1].mean(),xy_mm=a[...,3].mean(),peak_N=a[...,4].mean(),
                        slide_gain_N=-d[...,1].mean(),instant_N=subset[:,:,:,j,40].mean(),
                        worst_I_A=d[...,28:34].max(),worst_tau_Nm=d[...,34:40].max()))
                stat[k]=np.column_stack((ok.mean(1),flags["task"].all(2).mean(1),d[...,1].mean((1,2)),d[...,4].mean((1,2))))
                if 1<=j<=7:
                    menu.append(ok)
                    good.append(ok&(d[...,1]<-.01).all(2))
            if group!="all":continue
            candidates=np.stack(menu)
            upper.append(dict(reference=ref,n=len(data),episodes=int(candidates[0].size),any=int(candidates.any(0).sum()),
                      common=int(candidates.all(2).any(0).sum()),substantial=int(np.stack(good).any(0).sum())))
            if ref!="reserved":continue
            for a,b in J_PAIRS:
                for i,label in enumerate(("joint","task","slide_N","peak_N")):
                    comparisons.append((dict(method=a,reference=b,metric=label,n=len(data)),(stat[a]-stat[b])[:,i]))
    effects,tests=model_effects(pred,actual)
    for label,table in (("prediction",tests),("control",comparisons)):
        records=[]
        for meta,q in table:
            h=student.ppf(1.-.025/len(table),len(q)-1)*q.std(ddof=1)/np.sqrt(len(q))
            records.append(dict(**meta,delta=q.mean(),lo=q.mean()-h,hi=q.mean()+h,lower=int((q<0).sum())))
        export(out/(label+"_pairs.csv"),records)
    for filename,table in (("closed",rows),("effect",effects),("actions",summary),("opportunity",upper),("choice",selection)):
        export(out/(filename+".csv"),table)
    result(dict(seed=JOINT_SEED,n=len(data),actual_trajectories=int(merge("runs").sum()),
          logical=int(np.prod(v.shape[:-1])),checks=int(merge("checks").sum()),modes=JOINT_FACTORS,
          models=SUR_NAMES,procedures=J_LABEL,prediction_tests=len(tests),control_tests=len(comparisons)))

def plan():
    verify_graph("dxsurrogate",True)
    jobs={f"p{i}":Task("mx_dxjointmodel.py",(i,),files=JOINT_FILES)for i in range(0,JOINT_N,JOINT_BLOCK)}
    jobs["summary"]=Task("mx_dxjointmodel.py",("summary",),tuple(jobs))
    return jobs

if __name__=="__main__":
    s=sys.argv[1];out=Path(os.environ["MX_OUT"])
    if s=="summary":summarize_joint(out)
    else:run_config(int(s),out)
