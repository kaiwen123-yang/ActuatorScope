"""Actual feedback under a packet-clock soft deadline. A stale decision is replaced before application."""
from mx_dxlawctl import *
from mx_flow import statcpu

LIVE_FILES=F_FILES+("dx_signal.py","mx_dxlawctl.py",DIR/"dxlawctl/summary/done.json")
def context_now(tr,start):
    # Recompute geometry from the currently received packet and known task, not actual surface.
    aim=tr["ref"]["request"]
    sign=float(np.sign(aim[-1,0]-aim[0,0]))
    return context(tr["d"],tr["geo"],tr["tape"][-1],start,sign,float(max(aim[:,3])))

def execute_online(tr,coef,j,method,models,gate,workers,pool,scheduled=True,fast=2):
    # The identified parameters and all accumulated state since free-space calibration are
    # ready before this request. Report setup separately and never use a future motion trace.
    sim=tr["sim"];sim.restore(tr["initial"]);sim.sub=2
    clock=time.perf_counter
    t=clock()
    # No access to the contact-start packet while the pre-contact state is initialized.
    prior=dict(q=tr["d"]["q"].copy(),last=tr["tape"][-1].copy(),start=tr["tape"][-1].copy(),
               amp0=np.zeros(6),map=np.zeros((6,3)))
    known=dict(geo=tr["geo"],ref=prior,tape=tr["tape"])
    ctl=Stream(known,coef,j,method,models,gate,pool if workers>1 else None,workers)
    if ctl.bank is not None:ctl.bank.sub=fast
    setup=(clock()-t)*1.e3
    assigned=0
    samples=[];issued=[];flags=[];forces=[];choices=[];proposed=[];rows=[]
    wt=plant.robot(.3);weighted=wt,mj.MjData(wt)
    prep=0.
    start=clock()
    for k in range(LC):
        due=start+.05*k if scheduled else clock()
        slack=due-clock()
        if scheduled and slack>0.:time.sleep(slack)
        begin=clock()
        y=sim.x[OBS]+tr["noise"][k]
        # The current reference uses the already selected action and a separate low-level path.
        if k==0:
            cold=clock()
            ref=context_now(tr,y)
            prep=(clock()-cold)*1.e3
            ctl.w=ref
            ctl.tare=ref["amp0"].copy()
            ctl.e.ref=ref;ctl.e.filter.last=ref["start"].copy()
            if ctl.bank is not None:
                ctl.bank.ref=ref
                ctl.bank.mapping=np.ascontiguousarray(ref["map"][:,:2])
        low=clock()
        f,p=static_force(tr["geo"],weighted,ctl.e.m,y)
        current,acc,limit=next_forces(ref,k,p,f,ctl.integral,ctl.last,ctl.action)
        ready=clock()
        u,clip,estimate,choice,forecast=ctl.step(k,y)
        end=clock()
        if not np.array_equal(current,u)or limit!=clip or abs(acc-ctl.integral)>1.e-12:raise ValueError("committed")
        elapsed=(end-due)*1.e3
        if k in FORK_TICKS:
            # Reject before the next physics step. Later observations evolve under this actual choice.
            proposed.append(choice)
            if scheduled and elapsed>50.:ctl.action=0
            assigned=ctl.action
        else:assigned=0
        issued.append(current);flags.append(clip);forces.append(estimate);choices.append(assigned)
        s=clock()
        samples.append(sim.step(current,tr["real"][k*50:k*50+50]))
        sim_elapsed=(clock()-s)*1.e3
        rows.append([elapsed,(begin-due)*1.e3,(end-begin)*1.e3,(ready-low)*1.e3,(ready-due)*1.e3,sim_elapsed])
    record=(np.concatenate(samples),np.array(forces),np.array(flags),np.array(choices),np.stack(issued))
    return dict(y=evaluate_contact(ref,record),timing=np.array(rows),selected=np.array(choices)[list(FORK_TICKS)],
                proposed=np.array(proposed),setup=setup,reference_ms=prep,wire=record[4])

def replay_timed(tr,coef,j,name,a,sub):
    # Recompute low-level responses, holding the realized high-level choices fixed in the refinement check.
    sim=tr["sim"];sim.restore(tr["initial"]);sim.sub=sub
    m=.39+.21*coef[0]
    ref=tr["ref"];u=ref["last"];I=0.;prior=0
    v=[];wire=[];flags=[]
    weight=plant.robot(.3)
    pair=weight,mj.MjData(weight)
    for k in range(LC):
        y=sim.x[OBS]+tr["noise"][k]
        f,p=static_force(tr["geo"],pair,m,y)
        u,I,clip=next_forces(ref,k,p,f,I,u,prior)
        if k in FORK_TICKS:prior=a[FORK_TICKS.index(k)]
        elif k==FORK_TICKS[-1]+F_DEPTH:prior=0
        v.append(sim.step(u,tr["real"][k*50:(k+1)*50]));wire.append(u);flags.append(clip)
    record=(np.vstack(v),np.zeros(LC),np.array(flags),np.zeros(LC),np.stack(wire))
    return evaluate_contact(ref,record),record[-1]
