"""Streaming force estimator, local surface fit, action proposal and real-time request audit."""
from concurrent.futures import ThreadPoolExecutor
from dx_contactplan import *
PCLK=PPLAN+("dx_pressclock.py","mx_dxpress.py",DIR/"dxpress/summary/done.json")

def preliminary_fit(pkt,signals,kind):
    # Values are accumulated with every arrival. Nominal plane and stiffness are never the truth.
    x=np.stack(signals)
    return envelope_fit(pkt["ref"]["nominal"],x[:,0],x[:,1],x[:,2],kind)["model"]

def forecast_ahead(pkt,z,j,co,mat):
    # At t900 only the present command is known. Generate the t950 feedback from this model.
    ref=pkt["ref"];o=pkt["estimate"];geo=pkt["geo"]
    old_fn=o.fn;state=o.state();env=environments(mat,100)
    o.fn=predicted_contact()
    o.step(pkt["tape"][-1],env[:50])
    y=o.x[OBS]
    b=plant.robot(.30)
    f,p=static_force(geo,(b,mj.MjData(b)),pkt["m"],y)
    u,it,_=applied(ref,EDIT-1,p,f,pkt["integ"],pkt["tape"][-1],np.zeros(6))
    o.step(u,env[50:])
    x=snapshot(o)
    o.restore(state);o.fn=old_fn
    p=model_vector(geo,z,j,True)
    early=dict(ref=ref,tape=np.vstack((pkt["tape"],u)),integ=it,m=pkt["m"])
    return early,co,p,x,np.r_[mat,0.,0.,0.]

def direction_batch(draws):
    worlds=[f.result()for f in draws]
    return press_direction(worlds,weighted=True)

def forecast_tasks(args,pool,count,sub=1):
    draws=command_scenarios()[:count]
    return [pool.submit(make_pressure,args,e,sub,5)for e in draws]

def qualify_async(args,v,pool,doses,sub=2):
    if not np.any(v):return QBASE.copy(),0.,0
    def call(u):return press_forward(*args,a=u,sub=sub,refresh=4)["y"]
    workers=[pool.submit(call,step*v)for step in doses]
    base=call(QBASE)
    outcomes=[t.result()for t in workers]
    for r,y in zip(doses,outcomes):
        if qualifies(y,base):return r*v,float((base[:2]-y[:2]).min()),len(workers)
    return QBASE.copy(),0.,len(workers)

def restore_prefix(tr,z,j):
    # Return only the actual low-level observations and a setpoint register for replay checks.
    packet,st,early=prefix_hold(tr,z,j)
    return packet["obs"],packet["tape"]

def paced_contact(tr,z,j,observations,method,models,pool,pace=True):
    """Sensors stop at 950 ms. Last reference is committed. Decision must be ready at 1000."""
    assert method in ("physics","neural","noisy","early","early_noise")
    use_early=method.startswith("early")
    branch="impulse"if method=="physics"else "observer_pair"
    total=3 if method in ("noisy","early_noise")else 1
    now=time.perf_counter
    check=now()
    # File IO, one-time code warming and the free-space fit are not interpacket computation.
    # Reconstruct nominal geometry table from measured starting pose at setup, measured separately.
    req=tr["ref"]["request"]
    sign=float(np.sign(req[-1,0]-req[0,0]))
    ref=context(tr["d"],tr["geo"],tr["tape"][-1],observations[0],sign,float(req[:,3].max()))
    co=press_geo(ref)
    ctl=Control(dict(tr,ref=ref),z,j,"static",{})
    net=DirectNet("observer_pair",models["observer_pair"])if branch!="impulse"else None
    setup_ms=(now()-check)*1.e3
    elapsed=[];wake=[];work=[];tape=[];signals=[]
    direction=None;candidate=None
    # Physical replay of the 50ms arrivals. No post-decision sample enters this method.
    origin=now()
    for k in range(EDIT):
        due=origin+k*.050 if pace else now()
        if pace:
            remain=due-now()
            if remain>0.:time.sleep(remain)
        begin=now();y=observations[k].copy()
        u,flag,measured,_,rec=ctl.act(k,y)
        tape.append(u)
        f=rec["base"]
        if net is not None:f,_=net.forward(rec["x"],rec["base"],rec["mechanics"][:6],y)
        J=tr["geo"].terms(y[:6])[3]
        signals.append([rec["p"][2],J[2]@f[2:8],f[0]])
        if (k==EDIT-2 and use_early)or k==EDIT-1:
            pkt=dict(ref=ref,geo=tr["geo"],m=ctl.model.m,integ=ctl.i,tape=np.stack(tape),estimate=ctl.model.filter.obs)
            mat=preliminary_fit(pkt,signals,branch)
            if k==EDIT-2:
                args=forecast_ahead(pkt,z,j,co,mat)
                tasks=forecast_tasks(args,pool,total)
                direction=pool.submit(direction_batch,tasks)
            else:
                args=inputs_case(pkt,co,z,j,mat)
                if direction is None:
                    tasks=forecast_tasks(args,pool,total)
                    direction=pool.submit(direction_batch,tasks)
                v,m,n=direction.result()
                ready=now()
                # Validate actual steps under the latest common estimate. Stress samples influence
                # the direction, not the final nominal nonlinear selection.
                candidate,merit,count=qualify_async(args,v,pool,(.00028,.000105,.00004,.000014))
                requested=np.ascontiguousarray(ref["base"][EDIT:]+candidate)
                assert requested.shape==(44,6)and np.isfinite(requested).all()
        end=now()
        elapsed.append((end-due)*1.e3)
        wake.append((begin-due)*1.e3);work.append((end-begin)*1.e3)
    late=max(elapsed)>50.
    return dict(action=candidate,issued=QBASE.copy()if late else candidate.copy(),
        ms=np.array(elapsed),setup_ms=setup_ms,delay=np.array(wake),work=np.array(work),
        ready_ms=(ready-begin)*1.e3,merit=merit,margin=m,rows=n,calls=count,late=late),np.stack(tape)
