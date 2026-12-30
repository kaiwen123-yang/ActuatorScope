"""Learn a correction to actuator and task response derivatives. Only already issued commands and
measurements up to the 950 ms planning cut are used to create the inputs to each hypothesis."""
from jx_episode import (init_law,init_world,run_stream,ENV_FILES,plant,sw_sample,load_control)
from jx_control import HYPOTHESES,linearise,motion_scales,candidates
from dx_future import reserved_basis
from dx_directional import FD_IDX,FD_METRICS
from dx_duet import pack,save
from mx_flow import DIR,verify
import numpy as np

SENS_F=tuple(dict.fromkeys(ENV_FILES+("jx_transfer.py","mx_jxbridge.py","mx_jxparts.py",
                     DIR/"jxparts/summary/done.json",DIR/"jxforks/summary/done.json")))
SPLITS={"fit":(4020051,360),"check":(4020052,72)}
K_SENS=10
STEP_SENS=.10
B_SENS=3
SENS_SEEDS=(42301,42302,42303)
SENS_ROLES=("constant","row","context")
def case_number(part,i):
    return 4*(i//2)+i%2 if part=="fit"else i

def observe_cut(agent):
    # Force-estimator memory, recent measured innovations, and nominal geometry.
    h=agent.sensor.net.h
    return np.r_[h,agent.ctrl.adjust,agent.ctrl.pi.integral,agent.positions[-1]-agent.ref["nominal"],
           agent.rates[-1],agent.reports[-1],agent.signals[-1],agent.ctrl.pi.last-agent.ref["q"]].astype(float)
def featurize(origin,latent,models,hyp):
    worlds=candidates(origin,models[1]["fuse"],models[3],HYPOTHESES[hyp])
    info=[linearise(m)for m in worlds]
    c=motion_scales({"y":info[0]["output"]})
    sl=np.stack([r["G"]*c[None]for r in info])
    ctx=np.r_[latent,HYPOTHESES[hyp],origin[0]["inputs"][1][:4]]
    return dict(slope=sl,level=np.stack([v["output"][:30]for v in info]),context=ctx,column=c),info

def acquisition(sample,models,seed,i):
    tr,z,j,sign=sample
    env=init_world(sample,seed,i,2)
    controls=init_law(sample,models[0],"fuse",True)
    commands=[]
    try:
        for k in range(25):
            y=env.sensed(k)
            if k==0:controls.start_step(y,tr["d"]["m0"],sign)
            u,_,_,_=controls.step(k,y)
            commands.append(u)
            if k==19:origin=controls.predict();x=observe_cut(controls)
            if k<24:env.advance(k,u)
        label=controls.infer(models[2])
    finally:env.reset_parameters()
    # Conditional learning uses only the selected hypothesis. Deployment computes all three before selection.
    features,models0=featurize(origin,x,models,label)
    return features,np.stack(commands),label,models0

def perturbations(seed,i):
    rng=np.random.default_rng([seed,i,884])
    signs=rng.choice([-1.,1.],size=(K_SENS,48))
    # Independent directions at whole-parent level. QR improves local coverage.
    q,_=np.linalg.qr(signs.T)
    v=q.T*np.sqrt(48.)
    np.testing.assert_allclose(v@v.T/48.,np.eye(K_SENS),atol=1.e-10)
    return v
def experiment(part,i,models,seed=None):
    if seed is None:seed=SPLITS[part][0]
    idx=case_number(part,i)
    sample=sw_sample(seed,idx)
    features,cmd,label,_=acquisition(sample,models,seed,idx)
    basis=reserved_basis(5)
    v=perturbations(seed,idx)
    def outcome(delta):
        q=run_stream(sample,models,"fuse","stay",seed,idx,replay=(np.zeros(64,bool),True),fixed=delta)
        np.testing.assert_array_equal(q["cmd"][:25],cmd)
        assert int(q["decision"][6])==label
        return q["y"][FD_IDX]
    rows=[]
    for motion in v:
        delta=STEP_SENS*(basis@(motion*features["column"]).reshape(8,6))
        assert not delta[:5].any()
        rows.append((outcome(delta)-outcome(-delta))/(2.*STEP_SENS))
    plant.robot.cache_clear()
    return dict(**features,v=v),dict(delta=np.stack(rows),id=idx)
