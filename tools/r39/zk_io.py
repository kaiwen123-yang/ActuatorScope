"""ZK information boundary. The engine owns hidden mechanisms and response labels."""
from mx_qxmenu import controller,load_control,weigh,sw_sample,plant,init_world,CINPUT,history
from dx_contactbelief import envelope_fit,predicted_contact,environments
from dx_contact import ResponseArm,OBS
from dx_pressfast import snapshot
from dx_rate import model_vector
from of_policy import intervene
from dx_contactctl import evaluate_contact
from dx_duet import pack,save
from kv_feedback import measured
from kv_learn import intervals
import numpy as np
ZFILES=CINPUT+("mx_qxmenu.py","kv_bank.py","kv_feedback.py","dx_contactbelief.py","dx_ratemetrics.py","zk_io.py")
TAPS=("natural","positive","negative","null","opposite","fixed")
def probe(a,code):
    if not code:return
    # No use of surface, actual load or packets after k=18 in the prepared correction.
    r=a.ref
    if code in (1,2,5):
        dose={1:.012,2:-.012,5:.18}[code]
        v=dose*r["axis"][20]
    else:
        assert code in (3,4)
        J=a.geom.terms(r["qr"][20])[3]
        N=np.eye(6)-np.linalg.pinv(J)@J
        x=N@np.array([.20,-1.,1.,-.75,.25,1.])
        v=(1. if code==3 else -1.)*.00016*x/max(abs(x).max(),1.e-9)
        assert np.linalg.norm(J@v)<1.e-10
    a.pulse=True;a.tap[0]=v
    a.tap[1]=-v if code!=5 else -.18*r["axis"][21]
def state(a,obs,cmd):
    # k=24 has been absorbed; the actual u24 is already committed.
    src=a.obs.filter.obs.device.o
    q=np.stack(obs);u=np.stack(cmd);x=np.stack(a.sensor.raw);h=np.stack(a.sensor.memory)
    corr=np.stack(a.sensor.estimate)
    g=a.geom
    J=[];pos=[]
    for z in q:
        j,p=g.terms(z[:6])[3:5];J.append(j);pos.append(p)
    pos=np.stack(pos);J=np.stack(J)
    v=np.einsum("ij,ij->i",J[:,2],corr[:,1:7])
    height=pos[:,2];f=corr[:,0]
    k=len(q)
    pre=envelope_fit(a.ref["nominal"],height,v,f,"observer_pair",use=14)["model"]
    depth=(a.ref["nominal"]-height)*1.e3
    off=(pos-a.ref["request"][:k*50:50,:3])*1000
    prev=np.vstack([a.ref["last"],u[:-1]])
    local=x[:,6:].reshape(k,6,10)
    per=np.stack([q[:,:6]-a.ref["start"],u-a.ref["last"],u-prev,q[:,6:],
          q[:,6:]-q[0,6:],u-q[:,:6],a.ref["axis"][:k],J[:,2],
          corr[:,1:7],corr[:,7:13],local[:,:,8],local[:,:,9]],-1)
    fields=np.column_stack([depth,off,v,f,a.ref["request"][:k*50:50,3],x[:,:6]])
    diag=np.r_[a.coef[:7],a.ctrl.adjust,a.ctrl.pi.integral,a.ref["m0"],
          pre[0]-a.ref["nominal"],pre[1:],a.ref["start"]]
    return dict(per=per,obs=fields,memory=h,diag=diag,cmd=u,meas=q,mat=pre,
          anchor=snapshot(src),rotation=J,est=corr,nominal=a.ref["nominal"])
def report(a,log,sig,masks,u):
    v=np.vstack(log);wire=np.stack(u)
    assert abs(np.diff(wire,axis=0)).max()<=.02500001 and abs(wire-a.ref["q"]).max()<=.12000001
    score=evaluate_contact(a.ref,(v,np.asarray(sig),np.r_[False,masks[:-1]],np.zeros(64),wire))
    traj=intervals(measured(v,a.ref["request"],wire))
    return score,traj
def episode(s,m,w,r,i,tap=0,z=None,sub=2,rep=0,details=False,cut=24):
    a=controller(s,m,w,geometry=False);env=init_world(s,r,i,sub,rep)
    obs=[];wire=[];log=[];masks=[];sig=[]
    try:
        for k in range(64):
            y=env.sensed(k)
            if k==0:a.start_step(y,s[0]["d"]["m0"],s[3])
            if k==19:probe(a,tap)
            if k==24 and z is not None:intervene(a,z,np.zeros(2))
            u,f,h,clip=a.step(k,y);wire.append(u);obs.append(y);sig.append(h);masks.append(clip)
            if k==cut and details:
                fields=state(a,obs,wire)
                # Privileged measurements are used solely for training or evaluation.
                actual=snapshot(env.o);nominal=a.obs.filter.obs.device.o.args[0][30:36].copy()
                ratio=env.o.args[0][30:36].copy()/nominal-1.
                mat=env.c["env"][k*50,2:9].copy()
            log.append(env.advance(k,u))
    finally:env.reset_parameters()
    score,tr=report(a,log,sig,masks,wire)
    if not details:return dict(y=score,trace=tr,cmd=np.stack(wire))
    actual_force=np.vstack(log)[::50,50]
    return fields,dict(y=score,trace=tr,shift=ratio,true=actual,material=mat,
        force=actual_force,gain=env.c["kp"][cut-1]-1.,load=env.o.mass)
def prep(s,m,w,r,i,tap=0,cut=24):
    """Drive a real prefix, leave only the agent and arrived packets to the planner."""
    a=controller(s,m,w,geometry=False);env=init_world(s,r,i,2)
    obs=[];cmd=[]
    try:
        for k in range(cut+1):
            y=env.sensed(k)
            if k==0:a.start_step(y,s[0]["d"]["m0"],s[3])
            if k==19:probe(a,tap)
            u=a.step(k,y)[0];cmd.append(u);obs.append(y)
            if k<cut:env.advance(k,u)
    finally:env.reset_parameters()
    return a,state(a,obs,cmd)
