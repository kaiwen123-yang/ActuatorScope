"""Cross drive, material motion and a planned force command in independent closed-loop histories.
Labels, latent onset times and factor identities stay on the training/evaluation side.
"""
from mx_dxwaves import *
from itertools import product
OCT_FILES=WAVEFILES+("mx_dxwaves.py","dx_octet.py",DIR/"dxwaves/summary/done.json")
OCT_SPLITS={"train":(4019431,1024,8),"test":(4019432,192,4)}
OCT_CELLS=tuple(product((0,1),repeat=3))
OCT_CHECKS=("position","sensor","mechanism","oscillatory")

def excitation(seed,i,split):
    g=np.random.default_rng([seed,i,436])
    k=np.arange(LC)
    start=int(g.integers(15,27))
    h=int(g.integers(4,10))
    size=g.uniform(.00055,.0015)
    scale=g.choice([-1.,1.])
    gain=g.choice([-1.,1.])*g.uniform(.08,.24)
    t=np.maximum(0,k-start+1)
    if split=="train":
        # A smooth change in surface height independent of actuator dynamics.
        series=scale*size*smooth_ramp(t/h)
        dwell=int(g.integers(1,5))
        signs=g.choice([-1.,1.],size=LC);signs[0]=1.
        command=gain*signs[t//dwell]*(t>0)
    else:
        # Held-out rise/fall motion and a nonstationary command. No such pair in training.
        series=scale*size*smooth_ramp(t/h)*(1.-1.65*smooth_ramp((t-12.)/(h+2)))
        command=gain*np.cos(.46*t+.018*t*t)*(t>0)
    command[k>=50]=0.
    return series,command,start

def change_law(seed,i,split):
    if split=="train":return "smooth"
    return ("plateau","feedback_sensor","feedback","shifted")[i//4%4]

def scenario(tr,seed,i,split,driver,surface):
    delta,probe,start=excitation(seed,i,split)
    c=curve(tr,seed,i,change_law(seed,i,split)if driver else "steady")
    if surface:
        c["env"][:MSEC,2]+=np.repeat(delta,50)
        c["env"][-1,2]=c["env"][-2,2]
    return c,probe,start

def fork_session(tr,z,j,c,setting,pulse,sub=2,forks=True):
    view=permitted(tr)
    model=SplitObserver(view,z,j);ctrl=Delayed(view,z,j,"static",None,setting)
    ref=tr["ref"]
    ctrl.preview[:-1]+=ref["axis"][1:LC]*pulse[1:,None]
    world=LoadDependent(tr,c,sub)
    xs=[];ys=[];issued=[];planned=[]
    try:
        for k in range(LEN_D):
            observed=world.sensed(k)
            feat,u,opt,clip=causal_packet(model,ctrl,k,observed)
            state,theta,amp=world.truth(k)
            reply=paired_after(world,ref,k,u,opt,forks)
            xs.append(feat)
            ys.append(dict(state=state,theta=theta,response=reply,amp=amp,clip=np.array(float(clip))))
            issued.append(u);planned.append(opt[0])
    finally:world.reset_parameters()
    np.testing.assert_array_equal(issued[1:],planned[:-1])
    x,y=pack(xs),pack(ys)
    if forks:
        np.testing.assert_allclose(y["response"][:-1,1],y["response"][1:,0],rtol=0.,atol=1.e-10)
    return x,y,np.stack(issued)

def oct_parent(seed,i,split,check=False):
    spec=sample_setup(seed,i,split)
    tr=trial(seed,i,spec["program"],spec["surface"],strength=spec["strength"])
    z,j=calibrate(tr)
    inputs=[];labels=[];actions=[];tags=[];error=[]
    for slot,(drive,surface,act)in enumerate(OCT_CELLS):
        c,probe,start=scenario(tr,seed,i,split,drive,surface)
        x,y,u=fork_session(tr,z,j,c,spec["settings"],probe*act)
        if check and slot in (0,7):
            other=scenario(tr,seed,i,split,drive,surface)[0]
            v,w,r=fork_session(tr,z,j,other,spec["settings"],probe*act,forks=False)
            np.testing.assert_array_equal(r,u)
            for k in x:np.testing.assert_array_equal(x[k],v[k])
            np.testing.assert_array_equal(y["state"],w["state"])
            alt=scenario(tr,seed,i,split,drive,surface)[0]
            _,fine,_=fork_session(tr,z,j,alt,spec["settings"],probe*act,sub=4,forks=False)
            error.append(rms(y["state"][:,0]-fine["state"][:,0]))
        # Altering a proposed command at time start-1 affects observations only after start.
        if act:
            for k in x:
                n=start-1 if k in ("act","forecast")else start+1
                np.testing.assert_array_equal(x[k][:n],inputs[-1][k][:n])
            np.testing.assert_array_equal(y["state"][:start+1],labels[-1]["state"][:start+1])
            np.testing.assert_array_equal(u[:start],actions[-1][:start])
        if surface:
            for k in x:np.testing.assert_array_equal(x[k][:start],inputs[slot-2][k][:start])
        if drive:
            for k in x:np.testing.assert_array_equal(x[k][:c["start"]],inputs[slot-4][k][:c["start"]])
        inputs.append(x);labels.append(y);actions.append(u)
        tags.append([i,drive,surface,act,c["start"],start])
    plant.robot.cache_clear()
    return pack(inputs),pack(labels),np.stack(tags),np.stack(actions),error

def oct_jobs(split):
    _,n,b=OCT_SPLITS[split]
    return [split+str(i)for i in range(0,n,b)]
