"""Independent closed-loop execution for each repeated 200-ms decision rule.
No counterfactual label or future policy-branch telemetry is accessible at test time.
"""
import json
from scipy.stats import t as student
from dx_lawctl import *
from mx_dxforkforce import FORCE_FOLDS,B_FORCE
B_SIZE=4
TEST_SEED,TESTCOUNT=FORCE_FOLDS["check"]

def lock_models(out):
    from dx_lawscore import load_world,setup,predict_law,gather_records,loss
    setup(SEED_POLICY)
    path=verify(DIR/"dxlawscore/ridge")
    coef=np.load(path/"estimator.npz")["coef"]
    save(out/"ridge.npz",coef=coef)
    weights=get_contact_models()
    save(out/"sensor.npz",**weights["observer_pair"])
    x,y=gather_records("cal")
    # One simultaneous score per calibration parent. Report transfer under shift separately.
    ref=2.*x["ctx"][...,12::4].max(3)
    true=loss(y,ref)
    estimates=None;match=[]
    for kind in LEARNED:
        model=load_world(kind,SEED_POLICY)
        w=export_law(model)
        a,error=predict_law(model,x)
        diff=[]
        for j in range(12):
            m=LawCPU(kind,w)
            for t in range(LC):
                u=x["x"][j,0,t];tare=x["tare"][j,0];m.advance(u,tare)
                if t in FORK_TICKS:
                    h=FORK_TICKS.index(t)
                    z=m.query(u,tare,x["ctx"][j,0,h],x["physical"][j,0,h])
                    diff.append(float(np.max(abs(a[j,0,h]-z))))
        assert max(diff)<5.e-5
        match.append(max(diff));save(out/(kind+".npz"),**w)
        if kind=="rollout_joint":estimates=loss(a,ref)
    residual=(true-true[...,:1])-(estimates-estimates[...,:1])
    maxima=residual.max((1,2,3))
    rank=int(np.ceil(.95*(len(maxima)+1)))
    gate=float(np.sort(maxima)[rank-1])
    fixed=int(true.mean((0,1,2)).argmin())
    result(dict(gate=gate,rank=rank,parents=len(maxima),fixed=fixed,max_error=max(match),seed=SEED_POLICY,
             mean_cost=true.mean((0,1,2)).tolist()))

def weights(folder):
    d={k:dict(np.load(folder/(k+".npz")))for k in (*LEARNED,"sensor")}
    d["ridge"]=np.load(folder/"ridge.npz")["coef"]
    return d,json.loads((folder/"result.json").read_text())

def compare_prefix(out):
    W,cfg=weights(dep("models"))
    source=verify(DIR/"dxforkforce/check0")
    with np.load(source/"device.npz")as v:coefs=dict(v)
    with np.load(source/"input.npz")as v:physics=v["physical"]
    with np.load(source/"post.npz")as v:y=v["y"]
    checks=[]
    for i in range(8):
        tr=trial(TEST_SEED,i,C_DRIVER[i%4],PHASES[i%3])
        z=coefs["z"][i];j=int(coefs["mode"][i])
        r,f=full_policy(tr,z,j,"physical",W,disable=True)
        error=float(abs(f-physics[i,i%3]).max())
        assert error<3.e-5,error
        diff=[]
        for t,k in enumerate(FORK_TICKS):
            idx=slice((k+1)*50,(k+5)*50)
            val=attach_grade(r[0][idx],tr["ref"]["request"][idx])
            diff.append(abs(val-y[i,i%3,t,0]).max())
        assert max(diff)<2.e-5,diff
        checks.append([error,max(diff)])
    result(dict(physical=float(np.max(checks,0)[0]),execution=float(np.max(checks,0)[1]),n=len(checks)))

def run(first,out):
    W,cfg=weights(dep("models"))
    folder=verify(DIR/"dxforkforce"/f"check{first//B_FORCE*B_FORCE}")
    estimates=dict(np.load(folder/"device.npz"))
    results0=[];chosen=[]
    for i in range(first,first+B_SIZE):
        h=common(TEST_SEED,i,0)
        z,j=estimates["z"][i%B_FORCE],int(estimates["mode"][i%B_FORCE])
        for m in PHASES:
            tr=trial(TEST_SEED,i,C_DRIVER[i%4],m,shared=h)
            for sub in (2,4):
                tr["sim"].sub=sub
                measures=[];choices=[]
                for policy in EVALUATED:
                    r,pred=full_policy(tr,z,j,policy,W,cfg["gate"])
                    measures.append(evaluate_contact(tr["ref"],r))
                    choices.append(r[3][list(FORK_TICKS)])
                    if policy=="fixed":base=r[4]
                    np.testing.assert_allclose(r[4][:8],base[:8],rtol=0.,atol=1.e-12)
                    assert abs(np.diff(r[4],axis=0)).max()<.0250001
                results0.append(np.stack(measures));chosen.append(np.stack(choices))
        print(i,len(results0),flush=True);plant.robot.cache_clear()
    shape=(B_SIZE,len(PHASES),2,len(EVALUATED))
    history=np.stack(results0).reshape(*shape,40)
    decisions=np.stack(chosen).reshape(*shape,len(FORK_TICKS))
    save(out/"scores.npz",metrics=history,chosen=decisions)
    result(dict(first=first,n=B_SIZE,realized=int(np.prod(shape))))

def series(v):
    idx=np.arange(len(v))
    for k,name in enumerate(("same","drive","surface","both")):
        y=v[(idx%4>=2)==bool(k%2)]
        yield name,y[:,2:3]if k>=2 else y[:,:2]
    yield "all",v
    for j,f in enumerate(C_DRIVER):yield f,v[idx%4==j]
    for j,f in enumerate(PHASES):yield f,v[:,j:j+1]

def store_table(y,choices,ctrls,out):
    rows=[];pairs=[]
    for group,a in series(y):
        b=a[:,:,:,0]
        for i,k in enumerate(ctrls):
            q=a[:,:,:,i]
            summary=joint_contact(q,b)
            ct={k1:int(v.any(2).sum())if k1 in ("burden","over5")else int(v.all(2).sum())for k1,v in summary.items()}
            mask=np.r_[0:7,9:12,13:40]
            changed=(abs(q-b)[...,mask]>1.e-9).any((2,3))
            rows.append(dict(policy=k,group=group,parents=len(q),conditions=len(q)*q.shape[1],
                    changed=int(changed.sum()),**ct,**dict(zip(NAMES_C,q.mean((0,1,2))[:16])),
                    peak_current_increase=(q[...,28:34]-b[...,28:34]).max(),
                    peak_shaft_increase=(q[...,34:40]-b[...,34:40]).max(),
                    worst_peak=q[...,4].max(),worst_release=q[...,5].max()))
    for a,b in (("rollout_joint","fixed"),("rollout_joint","boost"),("rollout_joint","physical"),
                ("rollout_joint","ridge"),("rollout_joint","sensed_joint"),("rollout_joint","raw_joint"),
                ("rollout_joint","rollout"),("calibrated","fixed"),("benefit","fixed"),("limit5","fixed"),
                ("noload","fixed"),("physical","fixed")):
        u=ctrls.index(a);w=ctrls.index(b)
        for g,x in series(y):
            if g not in ("same","drive","surface","both","all"):continue
            d=(x[:,:,:,u]-x[:,:,:,w]).mean((1,2))
            for j in (0,1,2,3,4,9):pairs.append((dict(method=a,ref=b,group=g,metric=NAMES_C[j]),d[:,j]))
    tests=[]
    for q,d in pairs:
        r=student.ppf(1.-.025/len(pairs),len(d)-1)*d.std(ddof=1)/np.sqrt(len(d))
        tests.append(dict(**q,n=len(d),mean=d.mean(),low=d.mean()-r,high=d.mean()+r,better=int(sum(d<0))))
    export(out/"full.csv",rows)
    export(out/"pairs.csv",tests)
    counts=[]
    for i,k in enumerate(ctrls):
        ch=choices[:,:,:,i]
        for j,(normal,lateral)in enumerate(MENU):
            counts.append(dict(method=k,normal_N=normal,lateral_boost=lateral,selected=int(sum(ch.flatten()==j)),
                        decisions=ch.size))
    export(out/"choices.csv",counts)
    return len(tests)

def finish(out):
    records=[dict(np.load(dep(f"p{i}")/"scores.npz"))for i in range(0,TESTCOUNT,B_SIZE)]
    v=np.concatenate([r["metrics"]for r in records])
    choices=np.concatenate([r["chosen"]for r in records])
    pairs=store_table(v,choices,EVALUATED,out)
    result(dict(seed=TEST_SEED,n=TESTCOUNT,methods=EVALUATED,calibration=json.loads((dep("models")/"result.json").read_text()),
                 parity=json.loads((dep("parity")/"result.json").read_text()),pairs=pairs,trials=int(np.prod(v.shape[:-1])),
                 flips=int((choices[:,:,0]!=choices[:,:,1]).sum()),density_cases=int(choices[:,:,0].size)))

def plan():
    for g in ("dxforkforce","dxlawnative","dxlawtrain","dxlawscore"):verify_graph(g,True)
    jobs={"models":Task("mx_dxlawctl.py",("models",),files=F_FILES)}
    jobs["parity"]=Task("mx_dxlawctl.py",("parity",),("models",))
    for i in range(0,TESTCOUNT,B_SIZE):
        jobs[f"p{i}"]=Task("mx_dxlawctl.py",(i,),("models","parity"))
    jobs["summary"]=Task("mx_dxlawctl.py",("summary",),tuple(jobs))
    return jobs
if __name__=="__main__":
    out=Path(os.environ["MX_OUT"]);tag=sys.argv[1]
    if tag=="models":lock_models(out)
    elif tag=="parity":compare_prefix(out)
    elif tag=="summary":finish(out)
    else:run(int(tag),out)
