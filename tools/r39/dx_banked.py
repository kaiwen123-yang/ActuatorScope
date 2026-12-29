"""One stream with precomputed alternatives. Same candidate count and work in read and masked variants."""
from mx_dxswitch import *
BANK_FILES=SW_FILES+("mx_dxswitch.py","dx_banked.py",DIR/"dxswitch/fit_model/done.json",
                       DIR/"dxswitch/summary/done.json")
BANK_METHODS=("reserved","local","positive","common","mask","read","pulse_mask","pulse_read")
BANK_SEED=4019621
BANK_N=72
BANK_BLOCK=4
BANK_CLOCK=("elapsed","thread","jitter","feedback","wait","physics")
BANK_OP=("solver_ms","from_cut_ms","available","accepted","any_edit","applied","discarded","cancelled","label","used","differs")
GUARD_SEC=.002

def planning_bank(model,funcs,common,pool):
    t0=time.perf_counter()
    if common:
        a,h=joint_plan(model,funcs,"effects_robust",pool)
        bank=np.stack([a,a,a])
    else:
        cases=[intervened_model(model,funcs["effects"],g)for g in JOINT_FACTORS]
        noise=draw_scenarios(44,count=4)[:3]
        forecasts=[with_noise(c,v)for c in cases for v in noise]
        # Three independent three-scenario solves. The same work is done even when new evidence is masked.
        def fulfil(c):
            return project_future(forecasts[3*c:3*c+3])[0]
        bank=np.stack(map_order(pool,fulfil,range(3)))
    assert not np.any(bank[:,:5])
    t=time.perf_counter()
    return bank,t,1000.*(t-t0)

def bank_models():
    setup(41920)
    return (load_live_bs(),control_functions(),load_switch(verify(DIR/"dxswitch/fit_model")))

def bank_trial(sample,models,method,mechanism,worker=None,pool=None,replay=None,sub=2,return_bank=False):
    tr,z,j,sign=sample
    actor,functions,detector=models
    tick=time.perf_counter
    env=LoadDependent(tr,drive_switch(tr,JOINT_FACTORS[mechanism]),sub)
    planned=method in BANK_METHODS[3:]
    pulse=method.startswith("pulse")
    role=method if method in ("local","positive")else "main"
    before=tick()
    policy=PilotSwitch(tr["d"]["q"],tr["geo"],tr["tape"],z,j,actor,pulse,role,planned)
    prep=(tick()-before)*1.e3
    timed=replay is None
    records=[];sent=[];masks=[];tracking=[];inst=[];changes=[];clips=[];costs=[]
    edit=np.zeros((44,6));ongoing=None;arrival=False;accepted=False;cancelled=False;applied=False
    active=False;label=-1;use=-1;different=False
    epoch=tick()
    try:
        for k in range(LC):
            due=epoch+.050*k if timed else tick()
            if timed:
                delay=due-tick()
                if delay>0.:time.sleep(delay)
            start=tick();cpu=time.thread_time()
            y=env.sensed(k)
            if not k:policy.start_step(y,tr["d"]["m0"],sign)
            p=policy.ctrl.pi
            state=p.integral,p.previous_error
            u,f,s,limit=policy.step(k,y)
            wait=0.
            if planned and k==19:
                cut=due
                m=policy.make_model()
                if timed:ongoing=worker.submit(planning_bank,m,functions,method=="common",pool)
                else:solution=planning_bank(m,functions,method=="common",None)
            if k==24:
                label=int(select_shift(policy.evidence(),detector))
                if planned:
                    use=label if method.endswith("read")else 0
                    if timed:
                        before_wait=tick();guard=due+.05-GUARD_SEC
                        try:
                            solution=ongoing.result(timeout=max(0.,guard-before_wait))
                            arrival=solution[1]<=guard and tick()<=guard
                        except NoPlan:arrival=False
                        wait=tick()-before_wait
                    else:arrival=bool(replay[1])
                    if arrival and not any(masks):
                        bank=solution[0]
                        edit=bank[use]
                        active=bool(abs(edit).max()>1.e-10)
                        different=bool(abs(edit-bank[0]).max()>1.e-10)
                        accepted=True
            if active:limit=policy.amend(k,y,edit,limit)
            duration=time.thread_time()-cpu
            end=tick()
            late=(end>due+.050)if timed else bool(replay[0][k])
            if late:
                p.committed=u.copy()
                p.integral,p.previous_error=state
                cancelled=cancelled or active
                active=False
            change=active and k>=24 and k<LC-1 and abs(edit[k-19]).max()>1.e-10
            applied=applied or change
            at=tick()
            records.append(env.advance(k,u))
            costs.append(np.array((end-due,duration,start-due,end-start-wait,wait,tick()-at))*1.e3)
            masks.append(late);changes.append(change);clips.append(limit and not late)
            inst.append(f);tracking.append(s);sent.append(u)
    finally:env.reset_parameters()
    diag=np.zeros(len(BANK_OP));diag[8:10]=label,use
    if planned:
        if timed:solution=ongoing.result()
        bank,finish,work=solution
        potential=abs(bank[use]).max()>1.e-10
        diag[:]=[work,(finish-cut)*1.e3,arrival,accepted,potential,applied,potential and not applied,
                 cancelled,label,use,different]
        assert not any(changes[:24])and (accepted or not applied)
    v=np.vstack(records);cmd=np.stack(sent);mask=np.array(masks)
    np.testing.assert_array_equal(cmd[1:][mask[:-1]],cmd[:-1][mask[:-1]])
    np.testing.assert_array_equal(policy.ref["request"],tr["ref"]["request"])
    assert abs(np.diff(cmd,axis=0)).max()<.02500001 and abs(cmd-tr["ref"]["q"]).max()<.12000001
    history=(v,np.asarray(tracking),np.r_[False,clips[:-1]],np.r_[False,changes[:-1]],cmd)
    a=np.r_[evaluate_contact(policy.ref,history),rms(v[::50,50]-np.asarray(inst))]
    out=dict(y=a,ms=np.stack(costs),mask=mask,cmd=cmd,proposal=diag,prep_ms=prep)
    if return_bank:out.update(menu=bank)
    return out
