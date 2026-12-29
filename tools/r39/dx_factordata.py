"""Remove the coincident material / drift assignment and time coincidence of the octet pilot.
All test driver laws appear on all material families with both held-out feedback laws.
"""
from dx_octet import *
FA_FILES=OCT_FILES+("mx_dxoctet.py","dx_factordata.py",DIR/"dxoctet/summary/done.json")
FA_GRIDS={"fit":(4019471,512,8),"check":(4019472,384,8)}
FA_DRIVE=("plateau","feedback_sensor","feedback","shifted")

def fa_setting(seed,i,part):
    if part=="fit":
        g=sample_setup(seed,i,"train")
        return g["program"],g["surface"],g["strength"],g["settings"],"smooth"
    assert part=="check"
    return C_DRIVER[i%4],C_MATERIALS[(i//16)%3],2.,POLICY_TEST[(i//48)%2],FA_DRIVE[(i//4)%4]

def fa_conditions(tr,seed,i,part,drive,surface):
    split="train"if part=="fit"else "test"
    mode=fa_setting(seed,i,part)[-1]
    # Separate onset draws for the physical disturbance and the control command.
    delta,_,start=excitation(seed,i,split)
    _,probe,trigger=excitation(seed+539,i,split)
    c=curve(tr,seed,i,mode if drive else "steady")
    if surface:
        c["env"][:MSEC,2]+=np.repeat(delta,50)
        c["env"][-1,2]=c["env"][-2,2]
    return c,probe,start,trigger

def fa_parent(seed,i,part):
    drive,material,force,params,_=fa_setting(seed,i,part)
    tr=trial(seed,i,drive,material,strength=force)
    z,j=calibrate(tr)
    x=[];target=[];meta=[];cur=[];checks=[]
    for slot,(d,e,a)in enumerate(OCT_CELLS):
        c,probe,onset,trigger=fa_conditions(tr,seed,i,part,d,e)
        obs,y,u=fork_session(tr,z,j,c,params,probe*a,forks=False)
        if i<4 and slot==7:
            b=fa_conditions(tr,seed,i,part,d,e)[0]
            repeat,lab,tape=fork_session(tr,z,j,b,params,probe*a,forks=True)
            np.testing.assert_array_equal(u,tape);np.testing.assert_array_equal(lab["state"],y["state"])
            for k in obs:np.testing.assert_array_equal(repeat[k],obs[k])
            checks.append(i)
        if a:
            np.testing.assert_array_equal(target[-1][:trigger+1],y["state"][:trigger+1])
            np.testing.assert_array_equal(u[:trigger],cur[-1][:trigger])
            assert abs(u-cur[-1]).max()>1.e-8
        for k in obs:
            if a:np.testing.assert_array_equal(obs[k][:(trigger-1 if k in ("act","forecast")else trigger+1)],
                    x[slot-1][k][:(trigger-1 if k in ("act","forecast")else trigger+1)])
            if e:np.testing.assert_array_equal(obs[k][:onset],x[slot-2][k][:onset])
            if d:np.testing.assert_array_equal(obs[k][:c["start"]],x[slot-4][k][:c["start"]])
        x.append(obs);target.append(y["state"]);cur.append(u)
        meta.append([i,d,e,a,onset,trigger,c["start"]])
    plant.robot.cache_clear()
    return pack(x),np.stack(target),np.stack(meta),len(checks)

def fa_parts(part):
    seed,n,step=FA_GRIDS[part]
    return [part+str(i)for i in range(0,n,step)]
