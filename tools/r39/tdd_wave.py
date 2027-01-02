"""Fixed and self-fed future policies. Each mechanism has its own legal history and lead reference."""
from mx_tdc import (machines,TYPE,LABELS,KINDS,correct,metrics,np,prior,context,network,commands,
                   real,UNITS,WEIGHT,prediction,plant)
from tda_tangent import schedule_open,model_vector,forecast_native,identify,material,system,noise,clip_command
from mx_flow import DIR,verify
import json
METHODS=("initial",*KINDS,"raw_transfer","classic1","classic4")
CMP=(("transfer","initial"),("transfer","levels"),("transfer","action"),("transfer","physical"),
     ("transfer","classic4"),("transfer","classic1"),("transfer","cross"),("transfer","mass_gain"),
     ("transfer","small_inputs"),("raw_transfer","initial"))
def factor():
    return float(json.loads((verify(DIR/"tdc/summary")/"result.json").read_text())["selected"])
def bank(d,co,nets,ratio):
    state,laws=nets;z,x=prior(d,co,state)
    choices=[z,*[correct(laws[k],x,z,ratio)for k in KINDS],correct(laws["transfer"],x,z)]
    for n in (1,4):
        _,m=identify(d,co,2,None,n,0.)
        choices.append(m["z"])
    return np.stack(choices)
def react(d,mode,t,last,q,old):
    if mode==0:delta=.18*(d.ref[t-1]-q)
    else:delta=.25*((d.ref[t-1]-d.ref[t-2])-(q-old))
    proposal=d.cmd[t]+np.clip(delta,-.0012,.0012)
    return clip_command(proposal,last,d.q,.12,.025)[0]
def virtual(d,co,z,mode):
    p=model_vector(d.geo,z,2)
    v=forecast_native(p,co[:16],schedule_open(d.cmd[:16]),0,refresh=3,traces=True)
    state=v["snap"];old,q=v["tr"][-100::50,12:18]
    u=d.cmd.copy();tr=[]
    for t in range(16,48):
        u[t]=react(d,mode,t,u[t-1],q,old)
        old,q=q,state[0][12:18].copy()
        a=forecast_native(p,co[t:t+1],schedule_open(u[t:t+1]),0,initial=state,refresh=3,traces=True)
        assert abs(a["U"][0]-u[t]).max()<1.e-11
        state=a["snap"];tr.append(a["tr"][0,12:30])
    return u,np.stack(tr)
def forecast(r,i,s,nets,ratio,h):
    d,co=context(r,i,h,2,case=s,cut=10)
    z=bank(d,co,nets,ratio)
    y=[];u=[];gap=0.
    fixed=commands(d,r,i)
    for node in z:
        w=list(fixed);teacher=[]
        for k in (0,1):
            actions,states=virtual(d,co,node,k)
            w.append(actions);teacher.append(states)
        x=np.stack([prediction(d,co,node,m,False)for m in w])
        for index,t in enumerate(teacher):
            other=np.column_stack((x[index+3,:,:6],x[index+3,:,12:18],x[index+3,:,6:12]))
            gap=max(gap,float(abs(t[1:]-other).max()))
        y.append(x)
        u.append(np.stack(w)[:,16:])
    plant.robot.cache_clear()
    assert gap<1.e-10
    return dict(y=np.stack(y),u=np.stack(u),prefix=d.obs,z=z),gap
def closed(r,i,h,s,d,mode):
    tr,profile,gain=material(r,i,"brake",h,s)
    sim=system(tr,profile,r,i,2)
    eta=noise(r,i,48,0)
    u=d.cmd.copy();q=old=d.q.copy()
    for t in range(48):
        if t==2:sim.args[0][30:36]*=gain
        if t>=16:u[t]=react(d,mode,t,u[t-1],q,old)
        old,q=q,sim.x[12:18].copy()+eta[t,:6]
        sim.step(u[t],tr.e[t*50:t*50+50])
    return u
def assess(r,i,s,f):
    err=[];gaps=[];closure=[];impulse=0.
    for h in (0,1):
        d,co=context(r,i,h,2,case=s,cut=10)
        np.testing.assert_array_equal(f["prefix"][h],d.obs)
        x=commands(d,r,i)
        q=[*x,closed(r,i,h,s,d,0),closed(r,i,h,s,d,1)]
        values=[];seen=None
        for u in q:
            a,e,head=real(r,i,h,s,d,u)
            if seen is None:seen=head
            np.testing.assert_array_equal(seen,head)
            impulse=max(impulse,e);values.append(a)
        gaps.append(float(abs(f["u"][h,:,:3]-x[None,:,16:]).max()))
        closure.append(abs(f["u"][h,:,3:]-np.stack(q)[None,3:,16:]).mean((1,2,3))*1.e3)
        err.append(f["y"][h]-np.stack(values)[None])
    assert max(gaps)<1.e-10
    error=np.stack(err,1)
    tests=[]
    for c in ((0,1,2),(0,3,4)):
        tests.append(metrics(error[:,:,c])[0])
    plant.robot.cache_clear()
    return dict(results=np.stack(tests),policy_mrad=np.mean(closure,0)),max(gaps),impulse
