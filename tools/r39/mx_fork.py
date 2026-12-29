"""One causal branch point per trial. Simulate the past once, fork the same arrived state.

The public-facing forecast input excludes the true mechanism, future telemetry and
true future controllers. Fixed plans and new state-feedback laws are separate.
"""
from mx_linear import *
from mx_flow import dep,verify,result
from mx_roll import parent,TASKS,controller
import itertools as it

# Study roots never enter fitting or hyperparameter selection.
SCHEDULE=dict(brake=(750,1600),lift=(2500,2900),pad=(2350,2550),pull=(2600,2750))
STEPS=4
OPTIONS=np.array([0.,-1.,1.,-2.,2.])
LAW=np.array([0.,.18])
PROFILE=np.array([1.,1.,.65,.30])
METHOD=dict(brake="bank",lift="kinetic",pad="feedback",pull="fixed")
ALL=tuple(it.product(TASKS,range(2),range(2)))
VALKEY=("past","mat","config","base","initial","direction","ref","goal","jac","origin",
        "target","bias","lower","upper","axis","rate","slew","task")

def scenario(seed,i,task,side):
    q,d,s=parent(seed,i)
    rng=np.random.default_rng([seed,i,989])
    m=rng.uniform(.22,.55)
    if task=="brake":return schedule(task,q,d,(.24,.56)[side],400,sign=s)
    if task=="lift":return schedule(task,q,d,m,("same","lower")[side],1700.,s)
    if task=="pad":return schedule(task,q,d,m,("carry","handover")[side],(600.,900.,1200.)[i%3],s)
    if task=="pull":return schedule(task,q,d,m,("normal","drop")[side],rng.uniform(750,1250),s)
    raise ValueError(task)

def context(tr,cut):
    h=controller(tr,METHOD[tr.task])
    obj=tr.arm()
    q=[];amp=[];u=[]
    for t in range(0,cut,PERIOD):
        q.append(obj.x[12:18].copy());amp.append(obj.x[24:30].copy())
        req,_,_=h.act(t,q[-1],amp[-1],None)
        u.append(req);obj.step(req,tr.e[t:t+PERIOD])
    q.append(obj.x[12:18].copy());amp.append(obj.x[24:30].copy())
    return obj,h,np.array(q),np.array(amp),np.array(u)

def inputs(task,h,cut,goal,ref,axis,q,amp,u):
    # Known geometric prior and task setpoints only. Each law has the same reference clipping.
    g=h.g
    M=assemble(g)
    mat,L=state_matrices(M,axis)
    pos=q-g.q0;ctrl=u-g.q0
    # Final dummy value unused by filter_history.
    states,innov=filter_history(pos[None],amp[None],np.vstack([ctrl,np.zeros(6)])[None],g.g0,mat,L)
    vis=np.c_[pos,amp-g.g0/plant.KT,np.vstack([np.zeros(6),ctrl]),states[0],innov[0]]
    kind=TASKS.index(task)
    config=np.r_[g.q0,g.g0,axis,np.eye(4)[kind],M[-1].ravel()]
    _,_,_,J,p=g.terms(q[-1]);raw=[];follow=[]
    if task=="brake":
        v=goal[-1,:3]-goal[0,:3]
        if np.linalg.norm(v)>1.e-8:axis=v/np.linalg.norm(v)
    # target for position is future endpoint. Held phase reference is the task at the boundary.
    for j in range(STEPS):
        t=cut+j*PERIOD
        if task=="brake":
            # Mass estimate already fixed before the cut. Use no unseen controller packet.
            action,_,_=h.act(t,q[-1],amp[-1],None)
            base=action;r=ref[j]
        elif task=="lift":
            r=ref[j]
            base=g.compensate(r,-Z*h.estimate)
        elif task=="pad":
            r=g.q0-g.inv[:,2]*(goal[j,3]/900.)
            base=g.compensate(r,Z*(goal[j,3]-h.I))
        else:
            r=q[-1]
            base=g.compensate(g.q0,axis*max(0.,goal[j,3]-h.bias))
        raw.append(base-g.q0)
        follow.append(r-g.q0)
    # Matched corrections along task axis. Position gains use own measured/predicted q.
    direction=g.invJ(J)@axis*dict(brake=.003,lift=.003,pad=.0009,pull=.002)[task]
    radius=.32 if task=="pull" else .12
    slew=.036 if task=="pull" else .025
    return dict(past=vis[-10:],mat=mat,config=config,base=np.array(raw),initial=pos[-1],
        direction=direction,ref=np.array(follow),goal=goal[1:,:3]-p,jac=J,origin=g.p0-p,
        target=goal[1:,3],bias=ctrl[-1],lower=np.maximum(-radius,g.model.jnt_range[:,0]-g.q0),
        upper=np.minimum(radius,g.model.jnt_range[:,1]-g.q0),axis=axis,rate=np.array(radius),
        slew=np.array(slew),task=np.array(kind))

def prepare(seed,i):
    rows=[];memo=[]
    for task in TASKS:
        tr=[scenario(seed,i,task,k) for k in range(2)]
        for phase,cut in enumerate(SCHEDULE[task]):
            branch=[]
            for t in tr:
                obj,h,q,amp,u=context(t,cut)
                row=inputs(task,h,cut,t.target[cut:cut+201:50],t.ref[cut:cut+200:50],t.axis,q,amp,u)
                rows.append(row)
                memo.append(obj.state())
                branch.append(row)
            if phase==0 and task in ("pad","pull"):
                for k in VALKEY:np.testing.assert_array_equal(branch[0][k],branch[1][k])
    data={k:np.stack([r[k] for r in rows]).astype(np.float32) for k in VALKEY}
    assert all(np.isfinite(x).all() for x in data.values())
    return data,dict(x=np.stack([a for a,b in memo]),queue=np.stack([b for a,b in memo]))

def action(f,row,j,law,candidate,q,prev):
    d=f["base"][row,j]+PROFILE[j]*OPTIONS[candidate]*f["direction"][row]
    d+=LAW[law]*(f["ref"][row,j]-q)
    s=f["slew"][row]
    return np.clip(d,np.maximum(f["lower"][row],prev-s),np.minimum(f["upper"][row],prev+s))

def run_arm(tr,arm,start,state,data,row,law,candidate,sub):
    arm.restore(state)
    out=[];cmd=[]
    g=arm.geo
    prev=data["bias"][row].astype(float)
    for j in range(STEPS):
        lo=start+PERIOD*j
        v=arm.x[12:18]-tr.q0
        prev=action(data,row,j,law,candidate,v,prev)
        z=arm.step(tr.q0+prev,tr.e[lo:lo+PERIOD])
        out.append(z)
        cmd.append(prev)
    # At the final sample, position/current reflect past commands. Auxiliary forces use only that instant.
    end=start+PERIOD*STEPS
    tail=arm.step(tr.q0+prev,tr.e[end:end+1])
    y=np.concatenate(out)
    b=np.vstack((y[PERIOD::PERIOD],tail))
    assert b.shape==(STEPS,75)
    peak=y.reshape(STEPS,PERIOD,75)
    net=b[:,54:57]@tr.axis
    if tr.task=="brake":net,_=axial_weight(b[:,12:18],b[:,18:24],b[:,32:38],tr.mass)
    horizon=np.c_[b[:,12:18]-tr.q0,b[:,24:30]-g.g0/plant.KT,b[:,32:38]-g.g0,b[:,18:24],
               net,b[:,50],peak[:,:,59:71].max(1),peak[:,:,57].max(1)]
    err=(b[:,44:47]-tr.target[start+50:end+1:50,:3])*1000
    terr=(y[:,44:47]-tr.target[start:end,:3])*1000
    axis=tr.axis
    v=y[:,50]-tr.target[start:end,3]
    lateral=terr-np.outer(terr@axis,axis)
    peakv=np.linalg.norm(y[:,18:24],axis=1).max()
    full=np.r_[rms(np.linalg.norm(terr,axis=1)),rms(v),rms(np.linalg.norm(lateral,axis=1)),
               y[:,57].max(),peakv,y[:,71].sum(),
               rms(y[:,24:30],0),rms(y[:,32:38],0),y[:,59:71].max(0)]
    return dict(y=horizon,error=err,cmd=np.array(cmd),all=full)

def execute(seed,i,folder,parentslot,sub=2):
    loc=i-parentslot
    with np.load(folder/"legal.npz") as d:legal={k:v[loc] for k,v in d.items()}
    with np.load(folder/"plant.npz") as d:memo={k:v[loc] for k,v in d.items()}
    runs=[]
    for row,(task,phase,side) in enumerate(ALL):
        tr=scenario(seed,i,task,side)
        cut=SCHEDULE[task][phase]
        obj=tr.arm(sub)
        state=memo["x"][row],memo["queue"][row]
        for law in range(len(LAW)):
            for c in range(len(OPTIONS)):
                runs.append(run_arm(tr,obj,cut,state,legal,row,law,c,sub))
    outputs={k:np.stack([x[k] for x in runs]).reshape(len(ALL),len(LAW),len(OPTIONS),*runs[0][k].shape) for k in runs[0]}
    assert all(np.isfinite(v).all() for v in outputs.values())
    # Paired histories that cannot yet differentiate: same initial actions, regardless of strategy.
    for idx in (0,12):
        # TASKS=(pad,brake,lift,pull)
        assert ALL[idx][0] in ("pad","pull")
        np.testing.assert_array_equal(outputs["cmd"][idx,:,:,0],outputs["cmd"][idx+1,:,:,0])
        np.testing.assert_array_equal(outputs["cmd"][idx,0],outputs["cmd"][idx+1,0])
    # Fixed references cannot depend on execution telemetry.
    for row in range(len(ALL)):
        for c in range(len(OPTIONS)):
            prev=legal["bias"][row].astype(float)
            for j in range(STEPS):
                prev=action(legal,row,j,0,c,np.full(6,123.),prev)
                np.testing.assert_array_equal(prev,outputs["cmd"][row,0,c,j])
    return outputs

def batch(mode,seed,begin,end,out):
    if mode=="prefix":
        a,b=zip(*(prepare(seed,i) for i in range(begin,end)))
        for path,bank in (("legal",a),("plant",b)):
            save(out/(path+".npz"),**{k:np.stack([x[k]for x in bank])for k in bank[0]})
        result(dict(parents=end-begin,contexts=len(ALL)*(end-begin),root=seed))
    elif mode=="truth":
        parent_dir=dep(f"p{begin}")
        runs=[execute(seed,i,parent_dir,begin) for i in range(begin,end)]
        save(out/"actual.npz",**{k:np.stack([x[k] for x in runs])for k in runs[0]})
        result(dict(parents=end-begin,trajectories=(end-begin)*len(ALL)*len(LAW)*len(OPTIONS),root=seed))
    else:raise ValueError(mode)

if __name__=="__main__":
    batch(sys.argv[1],*map(int,sys.argv[2:5]),Path(os.environ["MX_OUT"]))
