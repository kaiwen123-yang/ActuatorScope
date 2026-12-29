"""Intervene around two strong running controllers from their own measured prefixes.
All choices are made from predictions. No per-axis metric is weakened.
"""
from mx_dxprefixbarrier import *
RC_FILES=tuple(dict.fromkeys(PB_FILES+("mx_dxprefixbarrier.py","dx_replan.py",
                DIR/"dxprefixbarrier/summary/done.json",DIR/"dxswitch/summary/done.json")))
RC_ROLES=("local","positive")
RC_WHICH=("fixed","gain")
RC_SEED=4019651
RC_N=96
RC_B=2
RC_POLICY=("stay","mask","robust","fixed_read","fixed_known","adaptive_robust","read","known")
RC_PLAN=("steady","weaker","stronger","robust","gain_weaker","gain_stronger","gain_robust")

def refit_feedback():
    x,y,_=collect_bs("fit")
    f=x["base"][...,4].astype(float);local=x["base"][...,0].astype(float)
    model=head_path("frozen","interaction",BS_SEED[0])
    with torch.no_grad():z=torch.cat([model(q)for q in torch.from_numpy(x["X"]).split(16,dim=0)]).numpy().astype(float)
    b=due_bs(f,z,.2)
    signal=local+np.maximum(0.,slow_lp(b-local))
    static=np.concatenate([branches_b(name)["static"][...,0]for name in fa_parts("fit")]).astype(float)
    design=sur_inputs(static[...,20:54],y[...,20:54].astype(float))
    coefs=[infer_coefficients((design,x[...,20:54]))["effects"]for x in (local,signal)]
    # Natural prefixes of the identification training split only. Estimate average sensitivity
    # of the measured gain coordinate to the signed programme change.
    raw=np.concatenate([np.load(verify(DIR/"dxswitch"/k,False)/"bank.npz")["history"]for k in switch_tasks("fit")])
    natural=raw[:,0,:,5:,6]
    sensitivity=(natural[:,2]-natural[:,1])*.22/.32
    assert raw.shape==(288,2,3,9,56)and np.isfinite(sensitivity).all()
    return np.stack(coefs),float(sensitivity.mean()),sensitivity.mean(0)

def positions_for(model,amount):
    a=np.asarray(amount)
    gain=1.+.7*np.sign(a)*np.maximum(abs(a)-.055,0.)
    return np.clip((1./gain[...,None]-1.)*model,-.018,.018)

def control_origin(sample,actor,role):
    tr,z,j,sign=sample
    env=LoadDependent(tr,drive_switch(tr,0.),2)
    p=PilotSwitch(tr["d"]["q"],tr["geo"],tr["tape"],z,j,actor,False,role,True)
    prefix=[]
    try:
        for k in range(20):
            y=env.sensed(k)
            if k==0:p.start_step(y,tr["d"]["m0"],sign)
            u,_,_,_=p.step(k,y)
            if k<19:env.advance(k,u)
            prefix.append(u)
    finally:env.reset_parameters()
    r=p.ref;a=p.ctrl;pi=a.pi
    law=envelope_fit(r["nominal"],np.asarray(p.positions),np.asarray(p.rates),np.asarray(p.reports),"observer_pair")
    source=SimpleNamespace(filter=SimpleNamespace(obs=SimpleNamespace(device=p.obs.filter.obs.device.o)))
    packet=dict(start=20,ref=r,mass=pi.mass,preview=pi.preview.copy(),I=pi.integral,last=pi.last.copy(),
        next=pi.committed.copy(),co=p.context_table(),geometry=a.geom,sensor=source,coef=z,mode=j)
    m=estimate_law(packet,law["model"])
    offset=a.offset[20:].copy()
    # plan[0] already reflects the k=19 adjustment. Do not apply it twice.
    m["plan"][1:,:6]+=positions_for(offset[1:],a.adjust)
    return m,offset,a.adjust,np.stack(prefix)

def adapted_shift(m,offset,adjust,fn,gain,rate):
    x=intervened_model(m,fn,gain)
    if not gain or not rate:return x
    t=np.arange(44)
    da=rate*gain*(1.-.5**np.maximum(0,t-1))
    new=np.clip(adjust+da,-.5,.5)
    action=x["plan"].copy()
    change=positions_for(offset,new)-positions_for(offset,adjust)
    action[2:,:6]+=change[2:]
    np.testing.assert_array_equal(action[:2],x["plan"][:2])
    return dict(x,plan=action)

def propose_rc(m,offset,adj,fn,sensitivity):
    noise=draw_scenarios(44,count=4)[:3]
    allplans=[np.zeros((44,6))];details=[]
    for mode in RC_WHICH:
        batch=[]
        for gain in JOINT_FACTORS:
            world=adapted_shift(m,offset,adj,fn,gain,0. if mode=="fixed"else sensitivity)
            variants=[with_noise(world,r)for r in noise]
            batch+=variants
            if mode=="gain"and gain==0.:continue
            proposal,info=project_future(variants)
            allplans.append(proposal);details.append(info)
        proposal,info=project_future(batch)
        allplans.append(proposal);details.append(info)
    paths=np.stack(allplans)
    assert paths.shape==(8,44,6)and not np.any(paths[:,:5])
    return paths,np.stack(details)

def simulate_rc(sample,actor,detector,role,shift,command,sub):
    tr,z,j,sign=sample
    c=PilotSwitch(tr["d"]["q"],tr["geo"],tr["tape"],z,j,actor,False,role,False)
    env=LoadDependent(tr,drive_switch(tr,shift),sub)
    trace=[];cmd=[];sig=[];flags=[]
    try:
        for k in range(LC):
            y=env.sensed(k)
            if k==0:c.start_step(y,tr["d"]["m0"],sign)
            if k==24:
                # First editable command is scheduled one full sample after this packet.
                c.ctrl.pi.preview[24:63]+=command[5:]
            u,f,s,cap=c.step(k,y)
            if k==24:
                obs=c.evidence();picked=int(select_shift(obs,detector))
            cmd.append(u);sig.append(s);flags.append(cap);trace.append(env.advance(k,u))
    finally:env.reset_parameters()
    path=np.stack(cmd)
    assert abs(path-tr["ref"]["q"]).max()<=.12000001 and abs(np.diff(path,axis=0)).max()<=.02500001
    marked=np.r_[np.zeros(20),abs(command).max(1)>1.e-10]
    rec=(np.vstack(trace),np.asarray(sig),np.r_[False,flags[:-1]],marked,path)
    return evaluate_contact(tr["ref"],rec),path,obs,picked

def centre_trial(i,seed,models,functions,sensitivity):
    sample=sw_sample(seed,i)
    proposals=[];details=[];starts=[]
    for idx,role in enumerate(RC_ROLES):
        m,offset,adjust,common=control_origin(sample,models[0],role)
        act,info=propose_rc(m,offset,adjust,functions[idx],sensitivity)
        proposals.append(act);details.append(info);starts.append(common)
    samples=[];decisions=[];costs=0;checks=0
    for sub in (2,4):
        for shift in JOINT_FACTORS:
            for j,role in enumerate(RC_ROLES):
                raw=[]
                for n,a in enumerate(proposals[j]):
                    if n and not np.any(a):
                        raw.append(raw[0].copy());continue
                    score,wire,obs,choice=simulate_rc(sample,models[0],models[2],role,shift,a,sub)
                    if not n:
                        original,seen,label=wire,obs,choice
                        if sub==2:np.testing.assert_array_equal(original[:20],starts[j])
                    else:
                        np.testing.assert_array_equal(wire[:25],original[:25])
                        np.testing.assert_array_equal(obs,seen)
                        assert choice==label
                        checks+=1
                    raw.append(score);costs+=1
                samples.append(raw);decisions.append(label)
    plant.robot.cache_clear()
    return dict(raw=np.asarray(samples).reshape(2,3,2,8,40),choice=np.array(decisions).reshape(2,3,2),
         diagnostics=np.stack(details),runs=costs,checks=checks)
