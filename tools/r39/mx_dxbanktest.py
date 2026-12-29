"""What can be gained by resolving the mechanism after the original plan is computed?
Execute each action bank independently and re-index only where pre-action observations match.
"""
from dx_banked import *
BKT_SEED=4019611
BKT_N=96
BKT_STEP=2
BKT_CODES=("reserved","mask","read","known","pulse_only","pulse_mask","pulse_read","pulse_known","local","positive")
BKT_COMPS=((2,1),(3,1),(6,5),(7,5),(6,2),(5,1),(4,0),(2,0),(6,0),(2,9),(6,9))

def generate_bank(sample,models,pulse):
    tr,z,j,sign=sample
    env=LoadDependent(tr,drive_switch(tr,0.),2)
    p=PilotSwitch(tr["d"]["q"],tr["geo"],tr["tape"],z,j,models[0],pulse)
    try:
        history=[]
        for k in range(20):
            y=env.sensed(k)
            if not k:p.start_step(y,tr["d"]["m0"],sign)
            u,_,_,_=p.step(k,y);history.append(u)
            if k<19:env.advance(k,u)
    finally:env.reset_parameters()
    bank,_,work=planning_bank(p.make_model(),models[1],False,None)
    return np.concatenate([np.zeros((1,44,6)),bank]),np.stack(history),work

def execute_one(sample,models,pulse,mechanism,edit,sub,role="main"):
    tr,z,j,sign=sample
    env=LoadDependent(tr,drive_switch(tr,mechanism),sub)
    p=PilotSwitch(tr["d"]["q"],tr["geo"],tr["tape"],z,j,models[0],pulse,role,False)
    records=[];sent=[];ctrl=[];inst=[];caps=[];change=[]
    try:
        for k in range(LC):
            y=env.sensed(k)
            if k==0:p.start_step(y,tr["d"]["m0"],sign)
            u,f,s,limit=p.step(k,y)
            limit=p.amend(k,y,edit,limit)
            if k==24:
                seen=p.evidence()
                chosen=int(select_shift(seen,models[2]))
            records.append(env.advance(k,u));sent.append(u)
            ctrl.append(s);inst.append(f);caps.append(limit)
            change.append(k>=24 and k<LC-1 and abs(edit[k-19]).max()>1.e-10)
    finally:env.reset_parameters()
    v=np.vstack(records);cmd=np.stack(sent)
    assert abs(np.diff(cmd,axis=0)).max()<.02500001 and abs(cmd-p.ref["q"]).max()<.12000001
    hist=(v,np.asarray(ctrl),np.r_[False,caps[:-1]],np.r_[False,change[:-1]],cmd)
    score=np.r_[evaluate_contact(p.ref,hist),rms(v[::50,50]-np.asarray(inst))]
    return score,chosen,seen,cmd

def factorial_run(i,models,seed=BKT_SEED):
    sample=sw_sample(seed,i)
    banks=[generate_bank(sample,models,k)for k in (False,True)]
    actual=[];out=[];masks=[];checks=0;runs=0
    for subtype in (2,4):
        a=[];v=[];flags=[]
        for origin,factor in enumerate(JOINT_FACTORS):
            y=[];rows=[];available=[]
            for pulse,(bank,prefix,ms)in enumerate(banks):
                scores=[]
                for n,edit in enumerate(bank):
                    if n and not np.any(edit):
                        scores.append(scores[0].copy());continue
                    m,j,seen,path=execute_one(sample,models,bool(pulse),factor,edit,subtype)
                    runs+=1
                    if subtype==2:np.testing.assert_array_equal(path[:20],prefix)
                    if n==0:
                        common=seen;ctrl=path;pred=j
                        if not pulse:start=path
                        else:np.testing.assert_array_equal(path[:20],start[:20])
                    else:
                        np.testing.assert_array_equal(path[:25],ctrl[:25])
                        np.testing.assert_array_equal(seen,common)
                        assert pred==j
                        checks+=1
                    scores.append(m)
                y.extend([scores[0],scores[1],scores[1+pred],scores[1+origin]])
                rows.append(scores)
                available.append((pred,int(abs(bank[1+pred]-bank[1]).max()>1.e-10)))
            for ref in ("local","positive"):
                y.append(execute_one(sample,models,False,factor,banks[0][0][0],subtype,ref)[0]);runs+=1
            a.append(rows);v.append(y);flags.append(available)
        actual.append(a);out.append(v);masks.append(flags)
    plant.robot.cache_clear()
    return dict(actions=np.array(actual),scores=np.array(out),choice=np.array(masks),checks=checks,runs=runs)

def collect_group(first,out):
    models=bank_models();parts=[]
    for i in range(first,first+BKT_STEP):
        v=factorial_run(i,models)
        parts.append(v);print(i,v["runs"],v["checks"],flush=True)
    q=pack(parts)
    assert all(np.isfinite(v).all()for v in q.values())
    save(out/"table.npz",**q)
    result(dict(first=first,runs=int(q["runs"].sum()),checks=int(q["checks"].sum())))

def evaluate_test(out):
    batches=[dict(np.load(dep("p"+str(i))/"table.npz"))for i in range(0,BKT_N,BKT_STEP)]
    merge=lambda k:np.concatenate([p[k]for p in batches])
    data=merge("scores").transpose(0,2,1,3,4)
    actions=merge("actions").transpose(0,2,1,3,4,5)
    signals=merge("choice").transpose(0,2,1,3,4)
    assert data.shape==(BKT_N,3,2,10,41)and actions.shape==(BKT_N,3,2,2,4,41)
    table=[];ident=[];tests=[];pairs=[];bounds=[]
    for p,label in enumerate(SW_PROFILES):
        d=signals[:,:,:,p]
        same=d[:,:,:,0]==np.arange(3)[None,:,None]
        ident.append(dict(preparation=label,n=BKT_N,conditions=int(np.prod(d.shape[:2])),
              correct_both=int(same.all(2).sum()),correct_first=int(same[...,0].sum()),
              false_alarm=int((d[:,0,0,0]!=0).sum()),different_edit=int(d[:,:,:,1].all(2).sum()),
              inconsistent=int((d[:,:,0,0]!=d[:,:,1,0]).sum())))
    for b in (0,4,8,9):
        base=data[:,:,:,b,:40];stats=[]
        for idx,key in enumerate(BKT_CODES):
            a=data[:,:,:,idx,:40]
            change=a-base
            flags=joint_contact(a,base)
            t={k:int(q.any(2).sum())if k in ("burden","over5")else int(q.all(2).sum())for k,q in flags.items()}
            good=flags["joint"].all(2)
            table.append(dict(method=key,reference=BKT_CODES[b],privileged=int(key.endswith("known")),n=BKT_N,
                 conditions=int(good.size),**t,repeat=int(good.all(1).sum()),large=int((good&(change[...,1]<-.01).all(2)).sum()),
                 force_N=a[...,0].mean(),slide_N=a[...,1].mean(),xy_mm=a[...,3].mean(),peak_N=a[...,4].mean(),
                 cost=preference(a).mean(),max_extra_A=change[...,28:34].max(),max_extra_Nm=change[...,34:40].max()))
            stats.append(np.column_stack((good.mean(1),flags["task"].all(2).mean(1),flags["burden"].any(2).mean(1),
                          *(a[...,k].mean((1,2))for k in (0,1,3,4)))))
        for p,label in enumerate(SW_PROFILES):
            possible=[];large=[]
            for j in range(1,4):
                y=actions[:,:,:,p,j,:40]
                q=joint_contact(y,base)["joint"].all(2)
                possible.append(q);large.append(q&((y-base)[...,1]<-.01).all(2))
            high=np.stack(possible)
            bounds.append(dict(reference=BKT_CODES[b],preparation=label,n=BKT_N,conditions=int(high[0].size),
                any=int(high.any(0).sum()),all_three=int(high.all(2).any(0).sum()),large=int(np.stack(large).any(0).sum())))
        if b:continue
        for a,b0 in BKT_COMPS:
            for j,metric in enumerate(("joint_vs_reserved","task_vs_reserved","burden_vs_reserved","force_N","slide_N","xy_mm","peak_N")):
                tests.append((dict(method=BKT_CODES[a],reference=BKT_CODES[b0],metric=metric),(stats[a]-stats[b0])[:,j]))
    for meta,z in tests:
        e=student.ppf(1.-.025/len(tests),len(z)-1)*z.std(ddof=1)/np.sqrt(len(z))
        pairs.append(dict(**meta,n=len(z),delta=z.mean(),lo=z.mean()-e,hi=z.mean()+e,lower=int((z<0).sum())))
    for name,rows in (("control",table),("identify",ident),("pairs",pairs),("possible",bounds)):
        export(out/(name+".csv"),rows)
    result(dict(n=BKT_N,seed=BKT_SEED,physical_simulations=int(merge("runs").sum()),
               interventions=int(merge("checks").sum()),tests=len(tests),methods=BKT_CODES,
               conditions=JOINT_FACTORS,logical=BKT_N*2*3*10))

def plan():
    verify_graph("dxswitch",True)
    jobs={f"p{i}":Task("mx_dxbanktest.py",(i,),files=BANK_FILES)for i in range(0,BKT_N,BKT_STEP)}
    jobs["summary"]=Task("mx_dxbanktest.py",("summary",),tuple(jobs))
    return jobs
if __name__=="__main__":
    op=sys.argv[1];out=Path(os.environ["MX_OUT"])
    if op=="summary":evaluate_test(out)
    else:collect_group(int(op),out)
