"""Independent closed-loop test on unseen drive and moving contact, all policies run on their own packets."""
from mx_dxoctscore import *
from mx_dxbudget import *
from dx_octet import scenario as oct_scenario
OL_FILES=OE_FILES+BUDGET_FILES+("mx_dxoctscore.py","mx_dxbudget.py",
                DIR/"dxoctscore/summary/done.json",DIR/"dxbudget/summary/done.json")
OL_SEED=4019451
OL_N=96
OL_STEP=2
OL_ARMS=(("local","direct"),("attention","mixed"),("attention","positive"),("attention","deadband"),
        *((k,"mixed")for k in (OCT_LIN,"plain","plain_pair","feature","feature_pair","coupled","coupled_pair",
              "feature_band","coupled_band")),
        ("coupled_band","direct"),("feature_band","direct"),("coupled_pair","direct"),
        ("coupled_band","positive"),("feature_band","positive"),("coupled_band","deadband"),
        ("coupled_pair","positive"),("feature_pair","positive"),(OCT_LIN,"positive"),("plain_pair","positive"))
OL_NAMES=tuple(k+"_"+way for k,way in OL_ARMS)
OL_COMBOS=tuple(product((0,1),repeat=2))
OL_TASKS=("stable","external","drive","both")
OL_TESTS=tuple(dict.fromkeys([*((i,0)for i in range(1,len(OL_ARMS))),*((i,1)for i in (2,3,4,6,8,10,11,12,18)),
        (6,5),(8,7),(10,9),(8,6),(10,8),(10,6),(10,4),(11,8),(12,10),(12,11),(12,13),(11,14),
        (10,15),(16,2),(17,2),(18,3),(16,12),(16,17),(16,19),(17,20),(16,21),(16,22)]))

def read_ol():
    base=read_models(verify(DIR/"dxphasecal/weights"))
    w={k:dict(np.load(verify(DIR/"dxoctfit"/name_oct(k,OCT_SEEDS[0]))/"packet.npz"))for k in OCT_KIND}
    w[OCT_LIN]=dict(np.load(verify(DIR/"dxoctfit"/OCT_LIN)/"packet.npz"))
    return base,w

def close_ol(tr,z,j,c,option,base,w,sub=2,check=None):
    k,method=option
    law=PhaseLaw(permitted(tr),z,j,"dynamic",BASE_GAINS,base,True)
    if k!="attention":
        code=OCT_KIND.get(k,k)
        law.net=Predictor(code,{code:w.get(k)})
    env=LoadDependent(tr,c,sub)
    data=[];actions=[];estimates=[];changes=[];clipped=[];signals=[]
    bias=0.
    try:
        for t in range(LC):
            p=law.pi;current=p.committed.copy()
            y=env.sensed(t)
            frame=law.observer.read(t,y,p.last,p.integral)
            d=make_observation(frame,tr["ref"],y)
            # No forecast or proposed action is needed by the observation head.
            state=law.net.forward(d)[0]
            local=float(d["aux"][23]);instant=float(state[0])
            bias=.8*bias+.2*(instant-local)
            adjust=instant-local if method=="direct"else bias
            if method=="positive":adjust=max(0.,adjust)
            if method=="deadband":adjust=np.sign(adjust)*max(0.,abs(adjust)-.05)
            signal=local+adjust
            clip=law.advance(t,signal,frame["p"],float(d["aux"][24]))
            assert np.array_equal(current,p.last)
            data.append(env.advance(t,current))
            estimates.append(instant);signals.append(signal)
            changes.append(abs(adjust)>1.e-8);clipped.append(clip);actions.append(current)
    finally:env.reset_parameters()
    u=np.stack(actions);values=np.vstack(data)
    assert abs(np.diff(u,axis=0)).max()<=.02500001 and abs(u-tr["ref"]["q"]).max()<=.12000001
    history=(values,np.array(signals),np.r_[False,clipped[:-1]],np.r_[False,changes[:-1]],u)
    y=evaluate_contact(tr["ref"],history)
    if check is not None:
        _,_,raw=run_budget(tr,z,j,c,check,base,sub,True)
        return float(abs(raw[-1]-u).max())
    return np.r_[y,rms(np.array(estimates)[20:46]-values[1000:2300:50,50])]

def confirm_ol():
    base,_=read_ol()
    gaps=[]
    for i in (0,7,11,14):
        tr,z,j=phase_trial(OL_SEED-1,i,False)
        for n,rule in enumerate(("base","unrestricted","positive","deadband")):
            c=oct_scenario(tr,OL_SEED-1,i,"test",1,1)[0]
            gaps.append(close_ol(tr,z,j,c,OL_ARMS[n],base,{},2,rule))
        plant.robot.cache_clear()
    assert max(gaps)<1.e-9,gaps
    result(dict(count=len(gaps),max_command_difference=max(gaps)))

def single_ol(first,out):
    base,w=read_ol()
    scores=[]
    for i in range(first,first+OL_STEP):
        tr,z,j=phase_trial(OL_SEED,i,False)
        for d,e in OL_COMBOS:
            for sub in (2,4):
                for option in OL_ARMS:
                    c=oct_scenario(tr,OL_SEED,i,"test",d,e)[0]
                    scores.append(close_ol(tr,z,j,c,option,base,w,sub))
            print(i,d,e,flush=True)
        plant.robot.cache_clear()
    summary=np.array(scores).reshape(OL_STEP,len(OL_COMBOS),2,len(OL_ARMS),41)
    assert np.isfinite(summary).all()
    save(out/"closed.npz",scores=summary)
    result(dict(first=first,parents=OL_STEP,trajectories=len(scores)))

def overall_ol(out):
    array=np.concatenate([np.load(dep("p"+str(i))/"closed.npz")["scores"]for i in range(0,OL_N,OL_STEP)])
    rows=[];tests=[];pairs=[]
    for tag,v in (("all",array),("novel_drive",array[np.arange(OL_N)%4>=2]),
                *((k,array[:,i:i+1])for i,k in enumerate(OL_TASKS))):
        for idx,k in enumerate(OL_NAMES):
            data=v[:,:,:,idx]
            for base in (0,1,2):
                flags=joint_contact(data[...,:40],v[:,:,:,base,:40])
                mark={key:int(h.any(2).sum())if key in ("burden","over5")else int(h.all(2).sum())for key,h in flags.items()}
                rows.append(dict(group=tag,method=k,baseline=OL_NAMES[base],n=len(v),conditions=int(np.prod(v.shape[:2])),
                    **mark,**dict(zip(NAMES_C,data[...,:16].mean((0,1,2)))),instant_slide_N=data[...,40].mean(),
                    max_pressure_N=data[...,4].max(),cost=preference(data[...,:40]).mean()))
        if tag not in ("all","both","novel_drive"):continue
        for left,right in OL_TESTS:
            d=(v[:,:,:,left]-v[:,:,:,right]).mean((1,2))
            for j in (0,1,3,4,7,40):
                name=NAMES_C[j]if j<40 else "instant_slide_N"
                tests.append((dict(group=tag,method=OL_NAMES[left],reference=OL_NAMES[right],metric=name),d[:,j]))
    for row,q in tests:
        h=student.ppf(1.-.025/len(tests),len(q)-1)*q.std(ddof=1)/np.sqrt(len(q))
        pairs.append(dict(**row,n=len(q),delta=q.mean(),lo=q.mean()-h,hi=q.mean()+h,lower=int((q<0).sum())))
    export(out/"control.csv",rows);export(out/"pairs.csv",pairs)
    result(dict(n=OL_N,seed=OL_SEED,model_seed=OCT_SEEDS[0],methods=OL_NAMES,conditions=OL_TASKS,tests=len(tests),
          trajectories=int(np.prod(array.shape[:-1])),checks=json.loads((dep("check")/"result.json").read_text())))

def plan():
    verify_graph("dxoctscore",True);verify_graph("dxbudget",True)
    jobs={"check":Task("mx_dxoctloop.py",("check",),files=OL_FILES)}
    for i in range(0,OL_N,OL_STEP):jobs[f"p{i}"]=Task("mx_dxoctloop.py",(i,),("check",))
    jobs["summary"]=Task("mx_dxoctloop.py",("summary",),tuple(jobs))
    return jobs

if __name__=="__main__":
    key=sys.argv[1];out=Path(os.environ["MX_OUT"])
    if key=="check":confirm_ol()
    elif key=="summary":overall_ol(out)
    else:single_ol(int(key),out)
