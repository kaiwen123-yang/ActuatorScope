"""Evaluation harness. The controller never receives the trial, hidden mechanism, future packets, or true force."""
from jx_control import CausalArm,compute_bank,CTRL_FILES,load_control
from dx_switch import sw_sample
from dx_jointmodel import drive_switch
from dx_temporal import LoadDependent
from dx_phase import clip_command,LC,evaluate_contact,rms,plant,NOISE
import numpy as np
import time
from concurrent.futures import ThreadPoolExecutor,TimeoutError as Miss

ENV_FILES=CTRL_FILES+("jx_episode.py",)
ELAPSED=("elapsed","thread","wake","work","wait","plant")
DECISION=("from_cut","solver_ms","available","accepted","planned","applied","label","use","cancelled","actual_edit","window_ms")
JS_ROOT=4020031
JS_PACE=4020032
J_CYCLES=(("local","stay"),("local","stack"),("gru","stay"),("gru","stack"),
          ("fuse","stay"),("fuse","nominal"),("fuse","stack"))
J_CYCLE_NAMES=tuple(a+"_"+b for a,b in J_CYCLES)

def latent(seed,i):
    # Known only to the environment and scoring harness. Balance direction, material and drive family.
    direction=(i//12)%3
    g=np.random.default_rng([seed,i,8831])
    change=(0.,-1.,1.)[direction]*g.uniform(.09,.27)
    start=int(g.choice([20,21,22]))
    kp=1.+change*g.uniform(.78,1.22,6)
    return direction,start,kp

def init_world(sample,seed,i,sub,repeat=0):
    tr=sample[0]
    category,first,ratio=latent(seed,i)
    q=drive_switch(tr,0.)
    q["kp"][first:]=ratio
    if repeat:
        q["noise"][25:]=np.random.default_rng([seed,i,9881,repeat]).normal(size=q["noise"][25:].shape)*NOISE
    return LoadDependent(tr,q,sub)

def init_law(sample,wires,role,planned=True,pulse=False):
    tr,z,j,_=sample
    return CausalArm(tr["d"]["q"],tr["geo"],tr["tape"],z,j,role,wires,pulse,planned)

def apply_now(agent,wire,edit,observation):
    a=agent.ctrl;p=a.pi;ref=a.ref
    assert p.step==25 and np.array_equal(p.last,wire)
    tip=agent.geom.terms(observation[:6])[4]
    raw=p.preview[24]+edit[5]+ref["axis"][25]*p.integral
    raw+=.60*(ref["map"][:,:2]@(ref["request"][1200,:2]-tip[:2]))
    g=1.+.7*np.sign(a.adjust)*max(abs(a.adjust)-.055,0.)
    raw+=np.clip((1./g-1.)*a.offset[25],-.018,.018)
    p.committed,flag=clip_command(raw,wire,ref["q"])
    p.preview[25:63]+=edit[6:]
    return flag

def run_stream(sample,models,role,style,seed,i,repeat=0,sub=2,replay=None,worker=None,pool=None,
               fixed=None,mask_info=False,pulse=False,keep=False):
    # The inference interface sees only numerical estimates and the current packet.
    # A fixed action is used only by the detached counterfactual scorer.
    tr,z,j,sign=sample
    wires,kernels,detector,rate=models
    planned=style!="stay" and fixed is None
    timed=replay is None
    assert not timed or fixed is None
    clock=time.perf_counter
    env=init_world(sample,seed,i,sub,repeat)
    t0=clock()
    agent=init_law(sample,wires,role,planned,pulse)
    prep=(clock()-t0)*1000.
    frames=[];times=[];mask=[];signals=[];issues=[];requests=[];clips=[];edits=[];state=[]
    active=False;applied=False;accepted=False;available=False;abort=False
    label=-1;used=-1;move=np.zeros((44,6));backup=None
    start=clock()
    try:
        for k in range(LC):
            due=start+.05*k if timed else clock()
            if timed:
                duration=due-clock()
                if duration>0.:time.sleep(duration)
            begin=clock();cpu=time.thread_time()
            y=env.sensed(k)
            if not k:agent.start_step(y,tr["d"]["m0"],sign)
            law=agent.ctrl;pi=law.pi
            past=(pi.integral,pi.previous_error)
            u,f,s,cap=agent.step(k,y)
            waiting=0.
            if k==19 and planned:
                cut=due
                packet=agent.predict()
                if timed:future=worker.submit(compute_bank,packet,kernels[role],rate,(style,),pool)
                else:result0=compute_bank(packet,kernels[role],rate,(style,))
            if k==24:
                label=agent.infer(detector)
                used=0 if mask_info else label
                if planned:
                    if timed:
                        w=clock();guard=due+.048
                        try:
                            result0=future.result(timeout=max(0.,guard-w))
                            available=(result0[2]<=guard and clock()<=guard)
                        except Miss:available=False
                        waiting=clock()-w
                    else:available=bool(replay[1])
                    if available and not any(mask):
                        accepted=True;move=result0[0][used,0]
                elif fixed is not None:move=fixed
                if abs(move).max()>1.e-10:
                    backup=pi.preview[25:63].copy()
                    cap=apply_now(agent,u,move,y);active=True
            elapsed_cpu=time.thread_time()-cpu
            end=clock()
            late=(end>due+.05)if timed else bool(replay[0][k])
            req=pi.committed.copy()
            if late:
                pi.committed=u.copy();pi.integral,pi.previous_error=past
                if active:pi.preview[25:63]=backup;abort=True;active=False
            changed=active and 24<=k<63 and abs(move[k-19]).max()>1.e-10
            applied=applied or changed
            t=clock()
            frames.append(env.advance(k,u))
            times.append(np.array((end-due,elapsed_cpu,begin-due,end-begin-waiting,waiting,clock()-t))*1.e3)
            mask.append(late);signals.append(s);issues.append(u);clips.append(cap and not late)
            edits.append(changed);state.append(f);requests.append(req)
    finally:env.reset_parameters()
    wall=solver=0.;potential=False
    if planned:
        if timed:result0=future.result()
        solver=result0[3];wall=(result0[2]-cut)*1000.
        potential=abs(result0[0][used,0]).max()>1.e-10
    v=np.vstack(frames);sent=np.stack(issues);lost=np.asarray(mask)
    np.testing.assert_array_equal(sent[1:],np.where(lost[:-1,None],sent[:-1],np.array(requests)[:-1]))
    np.testing.assert_allclose(agent.ref["request"],tr["ref"]["request"],rtol=0.,atol=1.e-9)
    assert not any(edits[:24])and abs(np.diff(sent,axis=0)).max()<.02500001
    assert abs(sent-agent.ref["q"]).max()<.12000001
    history=(v,np.array(signals),np.r_[False,clips[:-1]],np.r_[False,edits[:-1]],sent)
    performance=np.r_[evaluate_contact(agent.ref,history),rms(np.asarray(state)-v[::50,50])]
    out=dict(y=performance,ms=np.stack(times),mask=lost,cmd=sent,setup=np.array(prep),
             decision=np.array([wall,solver,available,accepted,potential,applied,label,used,abort,
                           float(abs(move).max()),300.]))
    if keep:
        out.update(evidence=agent.evidence(),measure=np.asarray(state),selected=move)
        if planned:out.update(bank=result0[0][:,0])
    return out
