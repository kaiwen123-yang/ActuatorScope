"""A simulation harness, visibly separated from the one-packet control interface."""
from t_controller import BrakingController,load_models,MODES
from mx_tdgplan import ROOTS,DIR,tag,verify,SPEC,NAMES,RULES
from tl_plant import material,system,noise,plant
from tm_program import score
from pathlib import Path
from mx_flow import digest
import numpy as np,json
def item(nets,r,i,l,mode="supported",mask=(True,True),check=True):
    h,rep,den=SPEC[l]
    tr,shape,gain=material(r,i,"brake",h,"dev")
    actor=BrakingController(tr.q0,tr.ref,tr.target[:,:3],int(tr.case),nets,mode)
    sys=system(tr,shape,r,i,den);eta=noise(r,i,48,rep,after=15)
    moves=[];outputs=[];obs=[];preview=0.;init_gap=0.;stage=None;test=None
    qp=verify(DIR/"tdgplan"/tag(r,i))
    for k in range(48):
        if k==2:sys.args[0][30:36]*=gain
        y=np.r_[sys.x[12:18],sys.x[24:30]]+eta[k]
        u=actor.tick(y,mask[0]if k==10 else mask[1])
        moves.append(u);obs.append(y)
        if k==10 and check:
            stage=actor.snapshot()
            assert len(stage)==2 and all(len(z)==42 and len(v)==6 for z,v in stage)
            if den==2 and not rep:
                a=actor.preview("hold")
                b=actor.preview("position");c=actor.preview("velocity")
                test=actor.preview(a["commands"])
                assert all(np.array_equal(a[key],test[key])for key in a)
                # Also check unshaped invocation and ensure reading it leaves the main branch unchanged.
                assert np.isfinite(actor.preview("position",0)["torque"]).all()
                with np.load(qp/"waves.npz")as f:
                    for j,v in ((0,a),(3,b),(4,c)):
                        m=RULES.index(mode)
                        p=np.column_stack([v[key]for key in ("q","current","velocity","torque","mean_load","peak_current","peak_torque")])
                        preview=max(preview,float(abs(p-f["y"][h,m,j]).max()),
                               float(abs(v["commands"]-f["u"][h,m,j]).max()))
        outputs.append(sys.step(u,tr.e[50*k:50*k+50]))
    if stage is not None:
        final=actor.snapshot()
        init_gap=max(float(abs(a-b).max())for s,t in zip(stage,final)for a,b in zip(s,t))
    if test is not None:
        old=actor.preview("hold")
        assert all(np.array_equal(old[key],test[key])for key in old)
    u=np.stack(moves)
    np.testing.assert_array_equal(u,actor.base+actor.change)
    assert [z["accepted"]for z in actor.log]==list(mask)
    y=score(tr,np.vstack(outputs),np.zeros(48))[:-1]
    cmd=scored=gap=0.
    if mask[0]==mask[1]:
        with np.load(qp/"plans.npz")as f:
            expected=f["base"][l].copy()
            if mask[0]:
                expected+=f["wire"][l,RULES.index(mode)]
                gap=float(abs(f["prefix"][l,RULES.index(mode)]-np.stack(obs)[:25]).max())
        with np.load(verify(DIR/"tdgscore"/tag(r,i))/"actual.npz")as f:
            truth=f["y"][l,NAMES.index(mode)if mask[0]else 0]
        cmd=float(abs(u-expected).max());scored=float(abs(y-truth).max())
    elif not mask[0]:
        assert not actor.change[:30].any()
    else:assert not actor.change[:16].any()
    assert max(cmd,scored,gap,init_gap,preview)<1.e-9,(r,i,l,mode,cmd,scored,preview)
    plant.robot.cache_clear()
    return [cmd,scored,gap,init_gap,preview]
def run():
    nets=load_models();records=[];keys=[]
    for r in ROOTS:
        for i in (0,1,30,31):
            for j in range(8):
                records.append(item(nets,r,i,j))
                keys.append((r,i,j))
        for mode in MODES:
            if mode=="supported":continue
            for j in (0,4):records.append(item(nets,r,0,j,mode))
    for b in ((False,False),(True,False),(False,True)):
        records.append(item(nets,ROOTS[0],0,0,mask=b,check=False))
    return dict(frozen_systems=8,supported=len(keys),other_modes=16,declined=3,
               episodes=len(records),max_delta=dict(zip(("command","score","prefix","state","preview"),np.max(records,0).tolist())),
               source_sha256=digest(Path(__file__).with_name("t_controller.py")))
if __name__=="__main__":
    print(json.dumps(run(),indent=2,sort_keys=True))
