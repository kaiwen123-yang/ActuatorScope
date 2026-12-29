"""Pressure-task intervention at t=1.00s, following a committed t=0.95s reference.
The same gravity-based low-level admittance is used after every candidate action.
"""
from dx_contactctl import *
from dx_project import active_solve,project_rows,active_fn
from dx_control import choose_directions

PRESSFILES=CLOSE_FILES+("dx_pressure.py","dx_project.py","dx_halfspace.cpp","dx_activeqp.cpp","dx_jointclock.py",
                        "dx_jump.py","mx_dxjump.py","dx_active.py","mx_dxguard.py","dx_guard.py","dx_clock.py",
                        "dx_paced.py","dx_realtime.py")
EDIT=20
REMAIN=LC-EDIT
HOLD=46-EDIT
QBASE=np.zeros((REMAIN,6))
PATH=np.array([0,3,8,13,19,24,27,31,36])
CURVES=np.column_stack([np.interp(np.arange(REMAIN),PATH,np.eye(9)[j])for j in range(8)])
assert CURVES.shape==(44,8)and not np.any(CURVES[-8:])
DIRECTIONS=np.einsum("ta,ij->aitj",CURVES,np.eye(6)).reshape(48,REMAIN,6)
STEPSIZE=(.001,.00035,.00012,.00004,.000014)
DELTA=1.e-6

def applied(ref,k,p,f,integral,last,extra):
    target=ref["request"][k*50]
    if 10<=k<54:integral=np.clip(.992*integral+np.clip(NORMAL_GAIN*(f-target[3]),-.38,.38),-2.8,2.8)
    else:integral*=.72
    raw=(ref["base"][k]+ref["axis"][k]*integral+.20*(ref["map"][:,:2]@(target[:2]-p[:2]))+extra)
    u,lim=clip_command(raw,last,ref["q"])
    return u,float(integral),lim

def prefix_hold(tr,z,j):
    o=tr["sim"];o.restore(tr["initial"])
    ref=tr["ref"]
    h=Control(tr,z,j,"static",{})
    frames=[];obs=[];sent=[];flags=[];reads=[]
    for k in range(EDIT):
        y=o.x[OBS]+tr["noise"][k]
        u,flag,f,choice,v=h.act(k,y)
        frames.append(o.step(u,tr["real"][50*k:50*(k+1)]))
        flags.append(flag);obs.append(y);sent.append(u)
        reads.append(dict(**v,acc=h.i))
    packet=dict(ref=ref,geo=tr["geo"],obs=np.stack(obs),tape=np.stack(sent),m=h.model.m,integ=h.i,
                readings=reads,estimate=h.model.filter.obs,flags=flags)
    return packet,o.state(),np.vstack(frames)

def continue_pressure(packet,guess,state,e,u=QBASE,noise=None):
    guess.restore(state)
    ref=packet["ref"];geo=packet["geo"]
    assert len(e)==50*REMAIN
    last=packet["tape"][-1];I=packet["integ"]
    weight=plant.robot(.3);pair=weight,mj.MjData(weight)
    v=[];cmd=[]
    for j in range(REMAIN):
        y=guess.x[OBS]
        if noise is not None:y=y+noise[j]
        f,p=static_force(geo,pair,packet["m"],y)
        last,I,flag=applied(ref,j+EDIT,p,f,I,last,u[j])
        cmd.append(last)
        v.append(guess.step(last,e[50*j:50*(j+1)]))
    return np.concatenate(v),np.array(cmd)

def lower(tr,pkt,state,early,acts,sub):
    o=tr["sim"];o.sub=sub
    env=tr["real"][EDIT*50:MSEC]
    actual=tr["noise"][EDIT:LC]
    rows=[]
    for action in acts:
        v,cmd=continue_pressure(pkt,o,state,env,action,actual)
        x=np.vstack([early,v]);u=np.vstack([pkt["tape"],cmd])
        rows.append(evaluate_contact(tr["ref"],(x,np.zeros(LC),np.zeros(LC),np.zeros(LC),u)))
    return np.stack(rows)

def outcome(v,ref):
    goal=ref["request"][EDIT*50:]
    err=v[:,50]-goal[:,3]
    xy=v[:,44:46]-goal[:,:2]
    end=HOLD*50
    # Cumulative pressure and planar error, then transmitted loads and pressure peak.
    return np.r_[rms(err),rms(err[:end]),1000*rms(np.linalg.norm(xy,axis=1)),
                 1000*rms(np.linalg.norm(xy[:end],axis=1)),v[:,57].max(),v[-300:,50].max(),
                 rms(v[:,24:30],0),rms(v[:,32:38],0),v[:,59:71].max(0),
                 np.mean(v[:end,50]<.1)]

def qualifies(y,z):
    d=y-z
    return (d[0]<-DRY and d[1]<-DRY and np.max(d[2:])<=DRY)

def pressure_inequalities(D):
    norm=np.linalg.norm(D,axis=-1)
    use=norm>1.e-6;use[:2]=True
    A=D[use]/np.maximum(norm[use,None],1.e-12)
    return dict(A=A,b=np.zeros(len(A)),t=D[:2]/np.maximum(norm[:2,None],1.e-12))

def fd_problem(pkt,world,state,env):
    run=lambda v:outcome(continue_pressure(pkt,world,state,env,v)[0],pkt["ref"])
    y=run(QBASE)
    g=np.stack([(run(DELTA*a)[:30]-run(-DELTA*a)[:30])/(2*DELTA)for a in DIRECTIONS],1)
    assert y.shape==(31,)and g.shape==(30,48)
    return dict(**pressure_inequalities(g),y=y,g=g,run=run)

def direction_bank(problem):
    A,b,t=problem["A"],problem["b"],problem["t"]
    d,m=choose_directions(A,b,t,[1.,1.])
    return d,m

def pressure_options(worlds):
    p=dict(A=np.vstack([x["A"]for x in worlds]),b=np.concatenate([x["b"]for x in worlds]),
           t=np.mean([x["t"]for x in worlds],0))
    vectors,m=direction_bank(p)
    best=QBASE.copy();score=0.;n=0
    for v in vectors:
        for step in STEPSIZE:
            a=step*(CURVES@v.reshape(8,6))
            gain=[]
            for w in worlds:
                y=w["run"](a);n+=1
                if not qualifies(y,w["y"]):break
                gain.append(float((w["y"][:2]-y[:2]).min()))
            else:
                if min(gain)>score:best=a;score=min(gain)
                break
    return best,m,n,score

def opportunity(i,family,mat,root=4017250):
    tr=trial(root,i,family,mat)
    z,j=calibrate(tr)
    p,s,h=prefix_hold(tr,z,j)
    problem=fd_problem(p,tr["sim"],s,tr["real"][EDIT*50:MSEC])
    choose,m,c,y=pressure_options([problem])
    results=np.stack([lower(tr,p,s,h,[QBASE,choose],sub)for sub in (2,4)])
    return m,c,y,results
