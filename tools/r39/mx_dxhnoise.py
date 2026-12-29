"""Unseen future packet sequences for each chosen plan, without replanning after seeing noise."""
from dx_hnoise import *
import json
from scipy.stats import t as student
HN_START=15
HN_SEED=4019121
HN_N=120
HN_STEP=2
NEVAL=4
HN_COMPARE=(("known9","known_one"),("inferred3","inferred_one"),("inferred9","inferred_one"),
            ("inferred17","inferred_one"),("whiten9","inferred9"),("whiten17","inferred17"),
            ("smaller9","inferred9"),("multiple","inferred9"),("static9","inferred9"),
            ("local9","inferred9"),("inferred9","known9"))

def eval_futures(tr,i,seed,first):
    out=[tr]
    for j in range(1,NEVAL):
        obs=tr["noise"].copy()
        if j==NEVAL-1:obs[first:]=0.
        else:obs[first:]=np.random.default_rng([seed,i,9140+j]).normal(size=obs[first:].shape)*NOISE
        np.testing.assert_array_equal(obs[:first],tr["noise"][:first])
        out.append(dict(tr,noise=obs))
    return out

def one(first,out):
    w=dict(np.load(verify(DIR/"dxphasecal/weights")/"smooth.npz"))
    data=[];params=[];edits=[]
    for i in range(first,first+HN_STEP):
        tr=trial(HN_SEED,i,C_DRIVER[i%4],C_MATERIALS[(i//4)%3])
        z,j=calibrate(tr)
        packet,actual=initialize_h(tr,z,j,HN_START,w)
        reference=privileged_model(tr,packet,actual,False)
        t0=time.perf_counter();models=package_models(packet,reference)
        ms=1.e3*(time.perf_counter()-t0)
        tapes=[];details=[]
        for name in SUN:
            if name=="none":u=np.zeros((LC-HN_START,6));diag=np.zeros(7)
            else:
                variants,options=choose_models(models,name)
                u,diag=screen_plan(variants,**options)
            tapes.append(u);details.append(np.r_[diag,ms])
        del models
        edits.append(tapes);params.append(details)
        values=[]
        for scenario in eval_futures(tr,i,HN_SEED,HN_START):
            pair=[]
            for sub in (2,4):
                actions=[]
                for u in tapes:
                    m,d=apply_horizon(scenario,packet,actual,u,sub)
                    np.testing.assert_array_equal(d[-1][:HN_START],actual["commands"])
                    actions.append(m)
                pair.append(actions)
            values.append(pair)
        data.append(values);plant.robot.cache_clear();print(i,flush=True)
    y=np.array(data);info=np.array(params)
    assert y.shape==(HN_STEP,NEVAL,2,len(SUN),40)and info.shape==(HN_STEP,len(SUN),8)
    assert np.isfinite(y).all()and np.isfinite(info).all()
    save(out/"table.npz",metrics=y,info=info,actions=np.array(edits))
    result(dict(first=first,n=HN_STEP,realizations=int(np.prod(y.shape[:-1]))))

def final_noise(out):
    q=[dict(np.load(dep(f"p{i}")/"table.npz"))for i in range(0,HN_N,HN_STEP)]
    y=np.concatenate([d["metrics"]for d in q]);info=np.concatenate([d["info"]for d in q])
    gathered=[];pairs=[];details=[]
    for tag,a in (("first",y[:,:1]),("unseen3",y[:,:3]),("zero",y[:,-1:])):
        base=a[:,:,:,0]
        outputs=[]
        for j,method in enumerate(SUN):
            v=a[:,:,:,j];delta=v-base
            r=joint_contact(v,base)
            joint=r["joint"].all(2)
            status={k:int(w.any(2).sum())if k in ("burden","over5")else int(w.all(2).sum())for k,w in r.items()}
            change=info[:,j,5]>1.e-10
            gain=-delta[...,1]
            gathered.append(dict(method=method,group=tag,parents=len(v),conditions=int(joint.size),changed=int(change.sum()),
                **status,all_clean=int(joint.all(1).sum()),one_or_more=int(joint.any(1).sum()),
                all_no_burden=int((~r["burden"]).all((1,2)).sum()),large=int((joint&(gain>.01).all(2)).sum()),
                full_gain_N=-delta[...,0].mean(),slide_gain_N=gain.mean(),avg_pass_gain_N=gain[joint].mean()if joint.any()else "",
                xy_gain_mm=-delta[...,3].mean(),max_shaft_Nm=delta[...,34:40].max(),max_current_A=delta[...,28:34].max(),
                predicted_gain=info[:,j,4].mean(),candidate_ms_median=np.median(info[:,j,6])))
            outputs.append(np.column_stack((joint.mean(1),joint.all(1),r["task"].all(2).mean(1),
                         r["burden"].any(2).mean(1),delta[...,0].mean((1,2)),delta[...,1].mean((1,2)))))
        for lhs,rhs in HN_COMPARE:
            A=outputs[SUN.index(lhs)]-outputs[SUN.index(rhs)]
            for j,key in enumerate(("joint","all_success","task","burden","force_N","slide_N")):
                pairs.append((dict(group=tag,method=lhs,reference=rhs,metric=key),A[:,j]))
    for meta,d in pairs:
        pad=student.ppf(1.-.025/len(pairs),len(d)-1)*d.std(ddof=1)/np.sqrt(len(d))
        details.append(dict(**meta,n=len(d),delta=d.mean(),lo=d.mean()-pad,hi=d.mean()+pad))
    export(out/"effect.csv",gathered);export(out/"pairs.csv",details)
    result(dict(seed=HN_SEED,n=HN_N,slot=HN_START,methods=SUN,forecasts=4019117,
             trials=int(np.prod(y.shape[:-1])),tests=len(pairs),bank_ms_median=float(np.median(info[:,0,-1]))))

def plan():
    verify_graph("dxhfixed",True)
    jobs={f"p{i}":Task("mx_dxhnoise.py",(i,),files=HN_FILES)for i in range(0,HN_N,HN_STEP)}
    jobs["summary"]=Task("mx_dxhnoise.py",("summary",),tuple(jobs))
    return jobs
if __name__=="__main__":
    arg=sys.argv[1];out=Path(os.environ["MX_OUT"])
    if arg=="summary":final_noise(out)
    else:one(int(arg),out)
