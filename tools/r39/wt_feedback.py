"""A causal paired low-level controller. The policy does not receive the actual held counterfactual.
Measured no-action outputs are unsealed separately in the evaluation wrapper."""
from mx_wtroutes import PRE,POP,BASE,batches,label,verify,DIR,np,packseq,sw_sample,tag,load_control,weigh,N,plant
from zk_io import controller,init_world,report,intervene
from zk_solve import wrap
from dx_phase import clip_command
from pathlib import Path
SOURCES=PRE+("wt_feedback.py","mx_wtroutes.py","dx_task.py","dx_switch.py","jx_control.py",
              DIR/"wtroutes/summary/done.json",DIR.parents[1]/"work/experiments/r39/wt_feedback.md")
CAUSAL=("old","physical","joint","gru","level","strong","blind","reference","physical_strong","decoupled")
ORACLE=("upper_physical","upper_joint","upper_gru","upper_anchor")
LABELS=("hold",*CAUSAL,*ORACLE)
def item(r,i):
    ix=POP.index((r,i));k=label(ix//N*N)
    with np.load(verify(DIR/"wtroutes"/k)/"plans.npz")as f:
        return {a:f[a][ix%N]for a in ("U","H","z")}
def forecast(d,h,k):
    z=d["z"][h]
    model={"physical":0,"physical_strong":0,"gru":2,"level":3}.get(k,1)
    x=d["H"][h,model];u=d["U"][h,model]
    if k=="blind":x=x*0.
    if k=="reference":u=z
    gain={"old":0.,"strong":1.,"physical_strong":1.}.get(k,.5)
    return z,u,x,gain
def actor(s,m,w,r,i,den,rep,setting,kind,diagnose=False):
    z,U,H,gain=setting
    scale=float(abs(z).max())
    ceiling=min(.00025,scale)
    assert not z[:5].any()and not U[:5].any()and not H[:6].any()and scale<=.003751
    a=controller(s,m,w,geometry=False)
    # Two independent filters. No real baseline command or unmodified future is available here.
    b=controller(s,m,w,geometry=False)if gain or diagnose else None
    env=init_world(s,r,i,den,rep)
    wire=[];ref=[];logs=[];signals=[];clips=[];steps=[];packets=[]
    try:
        for k in range(64):
            y=env.sensed(k);packets.append(y.copy())
            if not k:
                for arm in (a,b):
                    if arm is not None:arm.start_step(y,s[0]["d"]["m0"],s[3])
            if k==24:intervene(a,wrap(z),np.zeros(2))
            u,_,f,mask=a.step(k,y);cmd=a.ctrl.pi
            step=np.zeros(6)
            if b is not None:
                pkt=y if k<25 else y-H[k-25]
                q=b.step(k,pkt)[0]
                ref.append(q)
                if k<=29:np.testing.assert_array_equal(q,u)
                if 29<=k<63 and gain:
                    j=k+1-25
                    target=b.ctrl.pi.committed+U[j]
                    delta=target-cmd.committed
                    if kind=="decoupled":delta=U[j]-z[j]
                    proposal=np.clip(gain*delta,-ceiling,ceiling)
                    step=np.clip(z[j]+proposal,-scale,scale)-z[j]
                    extra,flag=clip_command(cmd.committed+step,u,a.ref["q"])
                    cmd.committed=extra;mask=mask or flag
                    assert abs(z[j]+step).max()<=scale+1.e-12 and abs(step).max()<=ceiling+1.e-12
            wire.append(u);signals.append(f);clips.append(mask);logs.append(env.advance(k,u));steps.append(step)
    finally:env.reset_parameters()
    result,_=report(a,logs,signals,clips,wire)
    return result,np.stack(wire),np.stack(ref)if ref else None,np.stack(steps),np.stack(packets)
def privileged(s,m,w,r,i,den,rep,base,U):
    # Explicit diagnosis outside actor(). Only this path can take a paired held future.
    env=init_world(s,r,i,den,rep);a=controller(s,m,w,geometry=False)
    log=[];wire=[];flags=[];signals=[]
    try:
        for k in range(64):
            q=env.sensed(k)
            if not k:a.start_step(q,s[0]["d"]["m0"],s[3])
            u=base[k];clip=False
            if k>=30:u,clip=clip_command(u+U[k-25],wire[-1],a.ref["q"])
            a.ctrl.pi.committed=u.copy()
            sent,_,f,_=a.step(k,q)
            np.testing.assert_array_equal(u,sent)
            wire.append(u);signals.append(f);flags.append(clip);log.append(env.advance(k,u))
    finally:env.reset_parameters()
    y,_=report(a,log,signals,flags[1:]+[False],wire)
    return y,np.stack(wire)
