"""Change only the incremental tangential control allocation, preserve the original gravity law."""
from mx_dxlawctl import *
CONTROLS_X=("base","boost","yaw","ends","weighted","normal_only","physical","physical_yaw",
            "physical_all","neural","neural_all","neural_cost","neural_limit")
EXTRA_FILES=F_FILES+("mx_dxlawctl.py","mx_dxlawaudit.py","dx_spread.py",DIR/"dxlawctl/models/done.json")

def maps(tr):
    ref=tr["ref"]
    J=tr["geo"].terms(ref["start"])[3]
    base=ref["map"][:,:2]
    weight=np.clip(abs(plant.KT*ref["amp0"])/plant.KP/.03,.08,1.)
    out=[]
    for v in (np.ones(6),np.r_[0.,np.ones(5)],np.r_[0.,np.ones(4),0.],weight):
        P=np.diag(v*v)
        mat=P@J.T@np.linalg.inv(J@P@J.T+.02**2*np.eye(3))
        out.append((.20*base+.45*mat[:,:2])/.65)
    np.testing.assert_allclose(out[0],base,rtol=1e-11,atol=1e-11)
    # Only the additional term is removed on low-authority axes, not the low-level command.
    np.testing.assert_allclose(out[1][0]*.65,base[0]*.20,atol=1e-12)
    np.testing.assert_allclose(out[2][[0,5]]*.65,base[[0,5]]*.20,atol=1e-12)
    return np.array(out)

def choose_spread(scores,k,cap):
    C=cost_estimate(scores,cap)
    e=scores[:,5:]-scores[0,5:]
    scale=np.maximum(.05*abs(scores[0,5:]),np.tile(np.repeat([.002,.001],6),2))
    if k=="neural_cost":
        C+=.012*np.maximum(0.,e/scale).max(1)
    elif k=="neural_limit":
        ok=(e<=.05*abs(scores[0,5:])+1.e-7).all(1)
        C=np.where(ok,C,np.inf)
    return int(np.argmin(C))

def spread_episode(tr,z,j,policy,W,actuation):
    ref=tr["ref"].copy();ref["map"]=ref["map"].copy()
    o=tr["sim"];o.restore(tr["initial"])
    g=tr["geo"];m=.39+.21*z[0]
    wt=plant.robot(.3);pair=wt,mj.MjData(wt)
    fixed=policy in ("base","boost","yaw","ends","weighted")
    learner=policy.startswith("neural")
    if not fixed:
        state=Observer(tr,z,j)
        sensor0=DirectNet("observer_pair",W["sensor"])
        bank=Bank(state,ref,1)
        if learner:net=LawCPU("rollout_joint",W["rollout_joint"])
    h0=ref["map"].copy()
    u=ref["last"].copy();I=0.;code=0;proj=0
    trace=[];flags=[];history=[];wire=[];issued=[];keys=[]
    for k in range(LC):
        y=o.x[OBS]+tr["noise"][k]
        f,p=static_force(g,pair,m,y)
        if not fixed:
            rec,signal,w=features_frame(sensor0,state,g,k,y,u,I)
            history.append([p[2],w,signal[0]])
        ref["map"][:,:2]=actuation[proj]if code>=5 else h0[:,:2]
        u,I,lim=next_forces(ref,k,p,f,I,u,code)
        if not fixed:
            x=np.r_[rec["x"],signal[:2]/2.,signal[2:8]/.08,signal[8:]/3.5,I,(u-ref["start"])/.05,MENU[code]]
            if learner:net.advance(x,ref["amp0"])
        step=0
        if k in FORK_TICKS:
            if fixed:
                index=("base","boost","yaw","ends","weighted").index(policy)
                code=0 if not index else 5
                proj=max(0,index-1)
            else:
                mat,ctx=surface_context(history,k,ref,p)
                cap=ref["request"][(k+1)*50:(k+5)*50,3].max()
                values=[];options=[]
                possible=[0]if policy in ("physical","neural","normal_only")else [1]if policy=="physical_yaw"else [0,1,2,3]
                for j0 in sorted(set([0]+possible)):
                    bank.mapping=np.ascontiguousarray(actuation[j0])
                    predicted=bank.branch(k,u,I,mat,None)
                    if not j0:canonical=predicted[:5].copy()
                    else:predicted[:5]=canonical
                    if learner:predicted=net.query(x,ref["amp0"],ctx,predicted)
                    if j0==0:
                        values.append(predicted[:5])
                        options.extend((v,0)for v in range(5))
                    if j0 in possible and policy!="normal_only":
                        values.append(predicted[5:])
                        options.extend((v,j0)for v in range(5,10))
                code,proj=options[choose_spread(np.vstack(values),policy,cap)]
            step=code
            keys.append([code,proj])
        elif k==FORK_TICKS[-1]+F_DEPTH:code=0;proj=0
        trace.append(o.step(u,tr["real"][k*50:k*50+50]));wire.append(u);flags.append(lim);issued.append(step)
    record=(np.vstack(trace),np.zeros(LC),np.asarray(flags),np.array(issued),np.stack(wire))
    metric=evaluate_contact(ref,record)
    return metric,np.array(keys),record[-1]
