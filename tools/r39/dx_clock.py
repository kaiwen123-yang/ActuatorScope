"""Profile a causal multi-rate control implementation with a conservative fallback.
No GPIO, bus or hardware. The 50ms budget here is the interpacket planning clock.
"""
from dx_realtime import *
CLOCKFILES=RTFILES+("dx_clock.py",)
def glance(geo,co,issued,z,j,hard,sub=1):
    p=model_vector(geo,z,j,hard)
    t=len(issued)
    out=forecast_native(p,co[:t],schedule_open(issued),t,72,sub=sub)
    return factor(out["obs"],out["H"],z,HDIMS[j],t)

def next_history(geo,co,issued,batch,hard,pool,sub=1):
    if pool is None:return [glance(geo,co,issued,w,j,hard,sub)for j,w in enumerate(batch)]
    calls=[pool.submit(glance,geo,co,issued,w,j,hard,sub)for j,w in enumerate(batch)]
    return [f.result()for f in calls]

def proposal_direction(d,geo,co,z,j,hard,sub=1,guard=1.,support="hinge"):
    # y at the next tick is deliberately not in this function's signature.
    p=model_vector(geo,z,j,hard)
    B=basis(support)
    snap=forecast_native(p,co[:P],schedule_open(d["u"][:P]),P,sub=sub)["snap"]
    core=forecast_native(p,co[P:],next_law(d),1,48,snap,d["xyz"],B,sub=sub)
    A,b,g=problem(core["score"],core["J"],core["region"],guard=guard)
    v,m=choose_directions(A,b,g)
    return (B@v[0].reshape(8,6) if v else EMPTY.copy()),m,len(A)

def vet(geo,co,d,z,j,hard,direction,pool,steps=STRIDE,sub=2):
    p=model_vector(geo,z,j,hard)
    h=forecast_native(p,co[:P],schedule_open(d["u"][:P]),P,sub=sub)
    def test(a):
        return forecast_native(p,co[P:],next_law(d,a),1,0,h["snap"],d["xyz"],sub=sub)["score"]
    match=float(np.mean(((d["obs"][1:]-h["obs"])/TOL)**2))
    if direction is None or not np.any(direction):return EMPTY.copy(),np.zeros((3,25)),match,0
    baseline=EMPTY.copy()
    if pool is None:
        value=test(baseline)
        for ix,r in enumerate(steps):
            u=direction*r
            diff=test(u)-value
            if admissible(diff):return u,diff,match,ix+1
    else:
        # One candidate on this thread, other four jobs on the bounded pool.
        checks=[pool.submit(test,direction*r)for r in steps]
        value=test(baseline)
        diffs=np.stack([f.result()-value for f in checks])
        ok=np.flatnonzero(admissible(diffs))
        if len(ok):return steps[ok[0]]*direction,diffs[ok[0]],match,len(steps)
    return baseline,np.zeros((3,25)),match,len(steps)

def allocate_buffers(q,path,rise,probe,hard,pool,sub=1):
    geo=Geometry(q);ref=make_ref(q,path,rise)
    front=history_commands(q,geo,probe)
    bank=templates(q,front)
    target=tip_ref(geo,ref)
    d=dict(q=q,goal=ref[LIVE::50],xyz=target[LIVE:],prepare_goal=target[:LIVE])
    co=compile_geo(d)
    pre=next_history(geo,co,front,np.zeros((3,67)),hard,pool,sub)
    return geo,ref,front,bank,d,co,pre

def prepare_law(geo,ref,front,bank,y):
    # Only packets already received. Nine packets give one whole extra interval before motion onset.
    if len(y)==10:m=mass_estimate(y,bank)
    elif len(y)==9:
        loss=np.sum(((bank[:,:9]-y)/np.repeat([.008,.35],6))**2,(1,2))
        w=np.exp(-.1*(loss-loss.min()))
        m=(w@np.arange(9)/10)/w.sum()
    else:raise ValueError(len(y))
    feed=ff(geo,ref,m,front[-1])
    return dict(u=np.vstack([front,feed[:P-START+1]]),base=feed[P-START+1:],m0=np.asarray(m))

def pipe(known,obs,kind,W,pool,early=13,sub=1,vet_sub=2,prep=10,support="hinge",guard=1.,extra=None):
    q,path,rise,probe=known
    hard=kind=="hard"
    assert early in (12,13,14)and prep in (9,10)
    now=time.perf_counter
    initial=now()
    geo,ref,front,bank,d,co,pre=allocate_buffers(q,path,rise,probe,hard,pool,sub)
    times=[(now()-initial)*1e3]
    packs=[];pending=None
    for t in range(prep,P+1):
        mark=now()
        y=obs[:t+1].copy()
        if t==prep:d.update(prepare_law(geo,ref,front,bank,y[1:]))
        if t>=START:
            packet=assimilation(y[1:],pre)
            packs.append(packet)
            if t==early and t<P:
                provisional=compact(packs)
                z0,j0=decide(provisional,"memory"if kind=="memory"else "smooth")
                args=({k:d[k]for k in ("q","u","base","goal","xyz")},geo,co,z0,j0,hard,sub,guard,support)
                if pool is not None:pending=pool.submit(proposal_direction,*args)
                else:direction,margin,nrows=proposal_direction(*args)
            if t<P:
                pre=next_history(geo,co,d["u"][:t+1],np.stack([a["z"]for a in packet]),hard,pool,sub)
                # For t=600 the job is allowed to span two 50ms intervals, but must join by 700ms.
                if pending is not None and t==P-1:direction,margin,nrows=pending.result()
            else:
                d["obs"]=y
                signal=encode(d,packs)if W is not None else compact(packs)
                z,j=decide(signal,kind,W)
                if early==P:
                    direction,margin,nrows=proposal_direction(d,geo,co,z,j,hard,sub,guard,support)
                update_ms=(now()-mark)*1.e3
                a,delta,err,count=vet(geo,co,d,z,j,hard,direction,pool,sub=vet_sub)
                if extra is not None:extra.update(co=co,packs=packs,geo=geo,proposal=direction)
        times.append((now()-mark)*1e3)
    sched=np.asarray(times)
    late=bool(np.any(sched[1:]>50.))
    return dict(action=a,expected=delta,z=z,mode=np.asarray(j),ms=sched,last_update_ms=update_ms,
                margin=margin,count=count,rows=nrows,residual=err,late=late,actual=EMPTY.copy()if late else a.copy()),d

def weights_ok(W,k,rows,seed=40401):
    from dx_learnrate import torch,load_model,tens,setup
    setup(0)
    batch=tens(pack(rows),"cpu")
    with torch.no_grad():z,logit,_=load_model(k,seed)(batch)
    a,b=zip(*[coefficients(v,W)for v in rows])
    e=max(abs(z.numpy()-a).max(),abs(logit.numpy()-b).max())
    assert e<5.e-5
    np.testing.assert_array_equal(logit.numpy().argmax(1),np.stack(b).argmax(1))
    return e
