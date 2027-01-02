"""Pre-commit to preparation with an identical short history, then price continuous future controllers.

The policy interface has no apparatus or seed identity. The simulation harness separately creates the
actual packets or outcomes. The late solve in this experiment uses no extra observation.
"""
from types import SimpleNamespace
from ty_belief import posterior,models,seed,plant,np,context
from tt_repair import infer,front
from tw_control import first,second,prepare,VERSIONS,pack
from tn_solver import positions,simulate
from tq_control import material,passage
from mx_core import clip_command
from tn_arm import replay
PREP=(0.,.00028,-.00028)
SIGHT=(10,18)
DIRECTIONS=("stay",*VERSIONS)
def network(name="state"):
    seed(94311)
    return models(name)
def truncate(d,k):
    # The unmodified reference after packet 9 is known from previous payload compensation.
    return SimpleNamespace(**dict(vars(d),cut=k,**{f:getattr(d,f)[:k+1]for f in ("obs","x","pri","geometry")}))
def upfront(d,nets):
    # No future lead command or fitted mass from packets 3-8 is available here.
    x=truncate(d,2)
    w=posterior(x,nets)
    return np.r_[x.q,d.ref[27]-d.q,float(d.span),x.obs.ravel(),w.mean,w.sd,w.z[-1,:16]]
def pulse(d,amount):
    out=d.cmd.copy()
    v=d.ref[27]-d.q
    direction=v/abs(v).max()
    for t,rate in zip(range(11,15),(1.,-.6,-.8,.4)):
        out[t]=clip_command(d.cmd[t]+amount*rate*direction,out[t-1],d.q,.12,.025)[0]
    # Slew in the following run may have to catch up if clipping happened.
    for t in range(15,24):out[t]=clip_command(d.cmd[t],out[t-1],d.q,.12,.025)[0]
    assert abs(out[24]-out[23]).max()<=.025000001
    assert abs(out-d.cmd).max()<=.000280001
    return out-d.cmd
def get_condition(r,i,h,den,rep,group,nets):
    d,co=context(r,i,h,den,rep=rep,case=group)
    tr,profile,gain=material(r,i,"brake",h,group)
    a=upfront(d,nets)
    def acquire(b):
        wire=d.cmd+b
        meas=passage(tr,profile,gain,r,i,den,rep,wire,18)
        np.testing.assert_array_equal(meas["obs"][:12],d.obs[:12])
        return SimpleNamespace(**dict(vars(d),**meas,cmd=wire))
    return d,co,a,acquire
def belief(d,co,nets,steps=1,mode="state"):
    # The only supervision used here is already absorbed by the fixed trained weights.
    if mode=="classic":
        from tn_kin import identify
        bank=[identify(d,co,m,None,steps,0.)for m in (0,2)]
        return bank,None
    w=posterior(d,nets);z=w.mean.copy()
    if mode=="partial":z[7:]=0.
    bank=[infer(d,co,None,m,z,steps)for m in (0,2)]
    return bank,w
def describe(d,b,x,coef):
    z=[]
    for m in b:
        meta=m[1]
        z.extend([meta["score"],meta["start"],meta["steps"],*meta["z"]])
    extra=np.r_[x.mean,x.sd,x.z[-1,:16]]if x is not None else np.zeros(150)
    # Never pad a masked history with data from the omitted suffix.
    return np.r_[d.q,d.ref[27]-d.q,d.span,d.mass,d.cut,coef,d.obs[-1],d.obs[-1]-d.obs[-3],z,extra]
def channel(d,co,bank):
    return np.stack([positions(d,simulate(p,co,d.cmd,d.goal))for p,_ in bank])
def propose(d,co,bank,mode,views):
    u,cert=first(d,co,views,mode)
    installed=front(d,u)
    v=prepare(installed,co,bank,38)
    repair,stats=second(installed,d.cmd,co,v,mode)
    assert not u[:24].any()and not repair[:38].any()
    return u+repair,np.r_[cert,stats]
def menu(d,co,raw,fit,posterior_state,coef,prices=True):
    views=prepare(d,co,fit,24)
    if prices:
        ref=channel(SimpleNamespace(cmd=raw,span=d.span,goal=d.goal),co,fit)
    commands=[];features=[]
    for label in DIRECTIONS:
        if label=="stay":u=np.zeros_like(raw);info=np.zeros(14)
        else:u,info=propose(d,co,fit,label,views)
        final=d.cmd+u
        assert abs(final-raw).max()<.001500001 and abs(np.diff(final,axis=0)).max()<.025000001
        assert abs(final-d.q).max()<.120000001
        commands.append(final-raw)
        if prices:
            after=channel(front(d,u),co,fit)
            delta=after-ref
            money=delta/np.maximum(abs(ref),1.e-4)
            features.append(np.r_[info,ref.ravel(),delta.ravel(),money.clip(-.5,.5).ravel(),
                      u.min(0),u.max(0),np.linalg.norm(u,axis=0),u[24],u[35],u[-1]])
    return np.stack(commands),np.asarray(features),describe(d,fit,posterior_state,coef)
def branches(r,i,h,den,rep,group,nets,mode="state",steps=1):
    d,co,a,acquire=get_condition(r,i,h,den,rep,group,nets)
    masked=truncate(d,10)
    bank,x=belief(masked,co,nets,steps,mode)
    wave=[];state=[];prices=[];packets=[]
    for z in PREP:
        bump=pulse(d,z)
        current=acquire(bump)
        packets.append(current.obs)
        new,m=belief(current,co,nets,steps,mode)
        blank=SimpleNamespace(**dict(vars(masked),cmd=d.cmd+bump))
        w=[];p=[];s=[]
        for src,models0,me in ((blank,bank,x),(current,new,m)):
            v,stats,feat=menu(src,co,d.cmd,models0,me,z)
            w.append(v);p.append(stats);s.append(feat)
        wave.append(w);prices.append(p);state.append(s)
    wave=np.array(wave)
    assert abs(wave[0,:,0]).max()<1.e-12
    return dict(pre=a,wire=wave,context=np.asarray(state),features=np.asarray(prices),prefix=np.array(packets),raw=d.cmd)
def actual(r,i,h,den,rep,group,branch):
    shape=branch["wire"].shape[:3]
    u=branch["wire"].reshape(-1,48,6)
    # The first action in this ordering is unmodified lead.
    z=dict(cmd=branch["raw"],delta=u,prefix=branch["prefix"][0,:11])
    costs,count,g=replay(r,i,h,den,z,rep=rep,case=group)
    tr,profile,gain=material(r,i,"brake",h,group)
    for j,x in enumerate(PREP):
        b=branch["wire"][j]
        assert np.array_equal(b[:,:,:24],np.broadcast_to(b[0,0,:24],b[:,:,:24].shape))
        seen=passage(tr,profile,gain,r,i,den,rep,z["cmd"]+b[0,0],18)
        g=max(g,float(abs(seen["obs"]-branch["prefix"][j]).max()))
    assert g<1.e-12
    return costs.reshape(*shape,56),count,g
def pair_data(r,i,group,nets):
    probes=[branches(r,i,h,2,0,group,nets)for h in (0,1)]
    np.testing.assert_array_equal(probes[0]["pre"],probes[1]["pre"])
    np.testing.assert_array_equal(probes[0]["prefix"][:,:3],probes[1]["prefix"][:,:3])
    count=0;errors=0.;a=[]
    for h,v in enumerate(probes):
        y,n,g=actual(r,i,h,2,0,group,v)
        count+=n;errors=max(errors,g);a.append(y)
    values=pack(probes);plant.robot.cache_clear()
    t={k:values[k].astype("f")for k in ("context","features")}
    t.update(pre=values["pre"][0].astype("f"),labels=np.stack(a))
    assert all(np.isfinite(x).all()for x in t.values())
    return t,count,errors
