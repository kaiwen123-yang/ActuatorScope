"""B remains in the feedback loop after the 950 ms observation cut.
C anticipates edits beginning at 1250 ms, using only predicted contact and sensor readings.
"""
from mx_dxsurrogate import *
from types import SimpleNamespace
JOINT_FILES=tuple(dict.fromkeys(FIT_SUR_FILES+("mx_dxsurrogate.py","dx_jointmodel.py",
       DIR/"dxsurrogate/fit/done.json",DIR/"dxsurrogate/summary/done.json")))
JOINT_N=96
JOINT_SEED=4019581
JOINT_FACTORS=(0.,-.16,.16)
JOINT_STATES=("steady","weaker","stronger")
JOINT_PLAN=("static","virtual","level","effects","static_robust","level_robust","effects_robust")
JOINT_ARMS=("reserved",*JOINT_PLAN,"pulse","adaptive","local","positive")
MAIN_B=("frozen","high20","mixed")
JOINT_LAG=5

def control_functions():
    with np.load(verify(DIR/"dxsurrogate/fit")/"coefs.npz")as f:
        return {k:new_kernel(tuple(f[k]))for k in SUR_NAMES}

def lock_gravity(controller):
    # The scalar gravity adjustment becomes a fixed feedforward tape. The integral, observer and
    # force estimates continue to react to new measurements. The 1000 ms command is already formed.
    a=controller.ctrl
    gain=1.+.7*np.sign(a.adjust)*max(abs(a.adjust)-.055,0.)
    replay=np.clip((1./gain-1.)*a.offset,-.018,.018)
    a.pi.preview[19:-1]+=replay[20:]
    a.offset=None

def control_model(controller,heights,speeds,estimated,z,j):
    a=controller.ctrl;p=a.pi;r=a.ref
    law=envelope_fit(r["nominal"],np.asarray(heights),np.asarray(speeds),np.asarray(estimated),"observer_pair")
    # Use the underlying virtual mechanical state, never the state of the independently executed plant.
    obs=SimpleNamespace(device=controller.obs.filter.obs.device.o)
    source=SimpleNamespace(filter=SimpleNamespace(obs=obs))
    pkt=dict(start=20,ref=r,mass=p.mass,preview=p.preview.copy(),I=p.integral,last=p.last.copy(),
        next=p.committed.copy(),co=expansion_by_stamp(r,20),geometry=a.geom,sensor=source,coef=z,mode=j)
    return estimate_law(pkt,law["model"])

def preview_input(tr,z,j,models):
    controller=ActuatorFeedback(tr,z,j,MAIN_B,models)
    a=controller.ctrl;p=a.pi;sim=tr["sim"];sim.restore(tr["initial"]);sim.sub=2
    heights=[];speeds=[];reported=[];prefix=[]
    for k in range(20):
        y=sim.x[OBS]+tr["noise"][k]
        u=p.committed.copy()
        r=controller.obs.read(k,y,p.last,p.integral)
        packet=make_observation(r,a.ref,y)
        f,q=controller.sensor.step(packet)
        heights.append(float(r["p"][2]))
        speeds.append(float(tr["geo"].terms(y[:6])[3][2]@r["base"][2:8]))
        reported.append(f)
        a.advance(k,q,r["p"],float(r["aux"][24]))
        prefix.append(u)
        if k<19:sim.step(u,tr["real"][50*k:50*(k+1)])
    lock_gravity(controller)
    return control_model(controller,heights,speeds,reported,z,j),np.stack(prefix)

def intervened_model(model,kernel,gain):
    args=list(model["inputs"]);p=args[0].copy()
    p[30:36]*=1.+gain
    args[0]=p
    return dict(model,inputs=tuple(args),basis=reserved_basis(JOINT_LAG),fn=kernel)

def joint_plan(m,funcs,key,pool=None):
    family=key.split("_")[0]
    robust=key.endswith("_robust")
    cases=JOINT_FACTORS if robust else (0.,)
    noise=draw_scenarios(44,count=4)[:3 if robust else 9]
    worlds=[with_noise(intervened_model(m,funcs[family],a),v)for a in cases for v in noise]
    assert len(worlds)==9
    change,note=project_future(worlds,pool)
    assert not change[:JOINT_LAG].any()
    return change,note

def test_pulse(tr):
    t=np.arange(20,LC)
    # Symmetric, fixed amplitudes. This diagnostic is never a selected action.
    magnitude=np.where((t>=25)&(t<29),.25,np.where((t>=29)&(t<33),-.25,0.))
    return magnitude[:,None]*tr["ref"]["axis"][20:]

def prediction_effects(m,funcs,changes):
    # Every model has exactly the same changes at each mechanism. Include a nonzero reference probe.
    forecasts=[]
    for key in SUR_NAMES:
        parts=[]
        for shift in JOINT_FACTORS:
            local=intervened_model(m,funcs[key],shift)
            parts.append([replay_horizon(local,a)["y"]for a in changes])
        forecasts.append(parts)
    return np.array(forecasts)

def drive_switch(tr,shift):
    # The hidden offset is first applied over the physical interval at 1000 ms.
    c=perturbation(tr,JOINT_SEED,0,"steady","test")
    c["kp"][20:]=1.+shift
    return c

def execute_b(tr,z,j,models,shift,edit,name,sub):
    setting=("local","original","direct")if name=="local"else ("frozen","high20","positive")if name=="positive"else MAIN_B
    locked=name not in ("adaptive","local","positive")
    controller=ActuatorFeedback(tr,z,j,setting,models)
    env=LoadDependent(tr,drive_switch(tr,shift),sub)
    p=controller.ctrl.pi;ref=tr["ref"]
    stream=[];cmd=[];ctrl=[];inst=[];clips=[];active=[]
    try:
        for k in range(LC):
            y=env.sensed(k)
            u,clip,f,s=controller.next(k,y)
            if k==19 and locked:lock_gravity(controller)
            apply=(locked and 19+JOINT_LAG<=k<LC-1 and abs(edit[k+1-20]).max()>1.e-12)
            if apply:
                raw=p.committed.copy()
                if clip:
                    point=tr["geo"].terms(y[:6])[4]
                    target=ref["request"][50*k,:2]
                    raw=p.preview[k]+ref["axis"][k+1]*p.integral+.60*(ref["map"][:,:2]@(target-point[:2]))
                p.committed,clip=clip_command(raw+edit[k+1-20],u,ref["q"])
            stream.append(env.advance(k,u))
            cmd.append(u);ctrl.append(s);inst.append(f);clips.append(clip);active.append(apply)
    finally:env.reset_parameters()
    values=np.vstack(stream);actions=np.stack(cmd)
    assert abs(actions-ref["q"]).max()<.12000001 and abs(np.diff(actions,axis=0)).max()<.02500001
    r=(values,np.array(ctrl),np.r_[False,clips[:-1]],np.r_[False,active[:-1]],actions)
    metrics=np.r_[evaluate_contact(ref,r),rms(values[::50,50]-np.asarray(inst))]
    return metrics,suffix(r,20,ref),actions,values[:1000].copy()

def run_joint(seed,i,models,funcs):
    tr=trial(seed,i,C_DRIVER[i%4],C_MATERIALS[(i//4)%3])
    z,j=calibrate(tr)
    model,common=preview_input(tr,z,j,models)
    empty=np.zeros((44,6));changes=[empty];notes=[]
    for key in JOINT_PLAN:
        act,note=joint_plan(model,funcs,key)
        notes.append(note);changes.append(act)
    changes.append(test_pulse(tr))
    pred=prediction_effects(model,funcs,changes)
    actual=[];score=[];n=0;checks=0
    for sub in (2,4):
        branch=[];performance=[]
        for j0,shift in enumerate(JOINT_FACTORS):
            v=[];y=[]
            for a,name in enumerate(JOINT_ARMS):
                change=changes[a]if a<len(changes)else empty
                if 0<a<=len(JOINT_PLAN) and not np.any(change):
                    v.append(v[0].copy());y.append(y[0].copy());continue
                m,q,path,hist=execute_b(tr,z,j,models,shift,change,name,sub)
                if sub==2 and name=="reserved":np.testing.assert_array_equal(path[:20],common)
                if j0==0 and a==0:prefix=hist
                if a==0:original=path
                if a<len(changes):
                    np.testing.assert_array_equal(path[:25],original[:25])
                    np.testing.assert_array_equal(hist,prefix)
                    checks+=1
                n+=1;v.append(m);y.append(q)
            branch.append(y[:len(changes)]);performance.append(v)
        actual.append(branch);score.append(performance)
    plant.robot.cache_clear()
    return dict(score=np.array(score),actual=np.array(actual),pred=pred,diag=np.array(notes),runs=n,checks=checks)
