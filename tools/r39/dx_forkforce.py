"""Feedback-law interventions on an already fitted drive. Only posted references and arrived telemetry.

At each fork the present command has been issued. The action applies to the next four
fresh feedback decisions, not to a recording of the baseline commands.
"""
from dx_contactplan import *
from mx_dxtouchctl import get_models

FORKFILES=PPLAN+("dx_forkforce.py",)
FORK_TICKS=tuple(range(7,52,4)) # 350..2550 ms
MENU=np.array([(bias,boost)for boost in (0.,.45)for bias in (0.,.08,-.08,.22,-.22)])
M_N=len(MENU)
PHASES=("linear","stiffen","spatial")
F_DEPTH=4
FS_LABELS=("force_rms","xy_rms","peak","mean","loss",
          *tuple(f"{name}{j+1}"for name in ("irms","trms","imax","tmax")for j in range(6)))
DIM_F=len(FS_LABELS)
def next_forces(ref,k,xy,f,integral,last,index):
    r=ref["request"][k*50];bias,boost=MENU[index]
    if 10<=k<54:integral=np.clip(.992*integral+np.clip(.28*(f-r[3]),-.38,.38),-2.8,2.8)
    else:integral*=.72
    raw=ref["base"][k]+ref["axis"][k]*(integral+bias)+(.20+boost)*(ref["map"][:,:2]@(r[:2]-xy[:2]))
    u,flag=clip_command(raw,last,ref["q"])
    return u,float(integral),flag

def features_frame(net,est,g,k,y,last,integral):
    rec=est.read(k,y,last,integral)
    state,pred=net.forward(rec["x"],rec["base"],rec["mechanics"][:6],y)
    _,_,_,J,p=g.terms(y[:6])
    return rec,state,J[2]@state[2:8]

def attach_grade(dense,goal):
    v=dense
    return np.r_[rms(v[:,50]-goal[:,3]),1e3*rms(np.linalg.norm(v[:,44:46]-goal[:,:2],axis=1)),
            v[:,57].max(),v[:,50].mean(),float((v[:,50]<.1).mean()),
            rms(v[:,24:30],0),rms(v[:,32:38],0),v[:,59:71].max(0)]

def alternatives(obj,env,geo,weighted,ref,m,k,last,value,noise0=None):
    assert k in FORK_TICKS and len(env)==(F_DEPTH+1)*50
    prev=obj.state()
    # The first command remains the same even when the chosen subsequent feedback law changes.
    obj.step(last,env[:50])
    snapshot=obj.state()
    goal=ref["request"][(k+1)*50:(k+1+F_DEPTH)*50]
    table=[]
    for index in range(M_N):
        obj.restore(snapshot)
        u=last;I=value
        seq=[]
        for j in range(1,1+F_DEPTH):
            packet=obj.x[OBS]
            if noise0 is not None:packet=packet+noise0[k+j]
            f,p=static_force(geo,weighted,m,packet)
            u,I,_=next_forces(ref,k+j,p,f,I,u,index)
            seq.append(obj.step(u,env[j*50:(j+1)*50]))
        table.append(attach_grade(np.concatenate(seq),goal))
    obj.restore(prev)
    return np.stack(table)

def model_branches(est,signals,k,last,value,ref,weighted):
    # Every item in signals is from a packet that is already present at k.
    height,velocity,force=np.stack(signals).T
    proposal=envelope_fit(ref["nominal"],height,velocity,force,"observer_pair")
    params=proposal["model"]
    obj=est.filter.obs
    old_fn=obj.fn
    try:
        obj.fn=predicted_contact()
        v=alternatives(obj,environments(params,(F_DEPTH+1)*50),est.filter.geo,weighted,ref,est.m,k,last,value,None)
    finally:obj.fn=old_fn
    m=np.r_[1.e3*(params[0]-ref["nominal"]),params[1]/1000.,params[2]/10.,params[3],
            proposal["spread"]/np.array([.001,400.,6.,.4]),proposal["active"]/14.]
    return m,v

def warm_record(tr,z,j,W,behavior,include_branches=True):
    ref=tr["ref"];g=tr["geo"];o=tr["sim"];o.restore(tr["initial"])
    wt=plant.robot(.3);weighted=wt,mj.MjData(wt)
    obs=Observer(tr,z,j);net=DirectNet("observer_pair",W["observer_pair"])
    inputs=[];intent=[];physics=[];labels=[];measure=[];wire=[]
    last=ref["last"].copy();I=0.;action=0
    for k in range(LC):
        y=o.x[OBS]+tr["noise"][k]
        r,est,velocity=features_frame(net,obs,g,k,y,last,I)
        f,p=static_force(g,weighted,obs.m,y)
        last,I,limit=next_forces(ref,k,p,f,I,last,action)
        measure.append([p[2],velocity,est[0]])
        # feedback state and current command, followed by the public upcoming task, not its outcomes
        inputs.append(np.r_[r["x"],est[:2]/2.,est[2:8]/.08,est[8:]/3.5,
                            I,(last-ref["start"])/.05,MENU[action]])
        wire.append(last)
        if k in FORK_TICKS:
            if include_branches:
                material,baseline=model_branches(obs,measure,k,last,I,ref,weighted)
                future=ref["request"][(k+1)*50:(k+5)*50:50]
                goal=np.column_stack(((future[:,:3]-p)*100.,future[:,3]*.5))
                intent.append(np.r_[material,goal.ravel()])
                physics.append(baseline)
                truth=alternatives(o,tr["real"][50*k:50*(k+5)],g,weighted,ref,obs.m,k,last,I,tr["noise"])
                labels.append(truth)
            action=int(behavior[FORK_TICKS.index(k)])
        elif k==FORK_TICKS[-1]+F_DEPTH:action=0
        o.step(last,tr["real"][k*50:(k+1)*50])
    return (dict(x=np.stack(inputs),ctx=np.array(intent),physical=np.array(physics),tare=ref["amp0"].copy()),np.array(labels),np.stack(wire))

def conditions_for(split,seed,i):
    # New parents, with a second split for transfer to independent actuation and spatial material change.
    rng=np.random.default_rng([seed,i,977])
    if split=="check":
        family=C_DRIVER[i%4];strength=2.;materials=PHASES
        history=np.zeros(len(FORK_TICKS),int)
    else:
        family=C_DRIVER[i%2];strength=rng.uniform(1.4,2.6);materials=PHASES[:2]
        history=rng.integers(0,M_N,len(FORK_TICKS))*(rng.random(len(FORK_TICKS))<.45)
        if split=="cal"or (i//2)%4==0:history*=0
    return family,strength,materials,history

def record_parent(split,seed,i,networks):
    family,strength,materials,history=conditions_for(split,seed,i)
    h=common(seed,i,0)
    data=[];labels=[];z=None
    for m in materials:
        tr=trial(seed,i,family,m,shared=h,strength=strength)
        if z is None:z,j=calibrate(tr)
        x,y,cmd=warm_record(tr,z,j,networks,history)
        assert np.all(abs(cmd-tr["d"]["q"])<=.120001)
        assert np.max(abs(np.diff(cmd,axis=0)))<=.02500001
        data.append(x);labels.append(y)
    return pack(data),np.stack(labels),dict(z=z,mode=j)
