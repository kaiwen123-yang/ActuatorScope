"""One-stream observer, coupled command and explicit fallback. No device access."""
from concurrent.futures import ThreadPoolExecutor
from dx_mixture import *
RTFILES=MFILES+("dx_realtime.py",)
def table_weights(k,seed=40401):
    from dx_learnrate import load_model
    m=load_model(k,seed)
    w={q:v.detach().numpy().copy()for q,v in m.state_dict().items()if q not in ("s","a")}
    # Route-only training zeros the correction after evaluating the two heads.
    # Mirror that ablation at export, including unused, randomly initialized weights.
    if k=="route":
        for name,value in w.items():
            if name.startswith(("slow.","corr.")):value.fill(0.)
    return w

def coefficients(obs,W):
    # Numpy equivalent of one float32 inference, independent of future forks.
    f=obs["feat"].astype("f");mask=obs["mask"].astype("f");root=obs["root"].astype("f")
    e=f[:,:,33:89].reshape(3,6,4,14)
    u=np.concatenate([f[:,:,:33],e[:,:,:,-2:].reshape(3,6,8),np.sqrt(np.mean(e**2,-1)+1.e-6),f[:,:,-14:]],2)
    lin=lambda a,s:a@W[s+".weight"].T+W[s+".bias"]
    swish=lambda v:v/(1.+np.exp(-np.clip(v,-50.,50.)))
    h=np.tanh(lin(swish(lin(u,"enc.0")),"enc.2"))
    mean=h.mean(1)
    a=lin(mean,"slow")
    b=lin(np.concatenate((h,np.broadcast_to(mean[:,None],h.shape)),2),"corr")
    v=.80*np.tanh(np.column_stack((a,b.transpose(0,2,1).reshape(3,66))))*mask
    z=(obs["z"].astype("f")+(root@v[:,:,None])[:,:,0]).clip(-1.,1.)
    J=obs["objective"][-1].astype("f")
    prior=-np.clip((J-J.min())/11.,0.,12.)
    inp=np.column_stack((mean,np.broadcast_to(mean.mean(0),mean.shape)))
    logits=prior+3.5*np.tanh(lin(swish(lin(inp,"logits.0")),"logits.2")[:,0])
    return z.astype(float),logits.astype(float)

def decide(obs,kind,W=None):
    if W is None:
        mode=0 if kind=="memory"else int(obs["mode"])
        return obs["z"][mode].copy(),mode
    coef,logits=coefficients(obs,W)
    j=int(np.argmax(logits))
    return coef[j].copy(),j

def observer(geo,co,issued,z,hard=False,pool=None):
    # Separate mathematical candidate worlds. Single sensor request on the calling thread.
    if pool is None:return predictions(geo,co,issued,z,hard)
    jobs=[pool.submit(anticipate,geo,co,issued,z[j],j,hard)for j in range(3)]
    return [f.result()for f in jobs]

def plan_rate(d,geo,co,z,j,hard=False,kind="hinge",multiple=True,guard=1.,steps=STRIDE,refresh=5,old=None):
    p=model_vector(geo,z,j,hard)
    hist=forecast_native(p,co[:P],schedule_open(d["u"][:P]),P,refresh=refresh)
    snap=hist["snap"]
    B=basis(kind)
    core=forecast_native(p,co[P:],next_law(d),1,48,snap,d["xyz"],B,refresh=refresh)
    y=core["score"]
    A,b,t=problem(y,core["J"],core["region"]if multiple else None,guard=guard)
    vectors,margin=choose_directions(A,b,t)
    val=EMPTY.copy();change=np.zeros_like(y);count=0
    # One line search per accepted direction. Zero is the default, never a credited improvement.
    for vector in vectors:
        direction=B@vector.reshape(8,6)
        for size in steps:
            action=direction*size
            cost=forecast_native(p,co[P:],next_law(d,action),1,0,snap,d["xyz"],refresh=refresh)["score"]
            count+=1
            if admissible(cost-y):change=cost-y;val=action;break
    return dict(action=val.copy(),expected=change,margin=margin,count=count,rows=len(b),
                residual=float(np.mean(((d["obs"][1:]-hist["obs"])/TOL)**2)))

def prior_context(q,path,rise,probe,hard=False,pool=None):
    # No post-start measurements are used here. Do not hide pose-dependent setup in online time.
    geo=Geometry(q);ref=make_ref(q,path,rise)
    front=history_commands(q,geo,probe)
    bank=templates(q,front)
    target=tip_ref(geo,ref)
    d=dict(q=q,goal=ref[LIVE::50],xyz=target[LIVE:],prepare_goal=target[:LIVE])
    co=compile_geo(d)
    pre=observer(geo,co,front,np.zeros((3,67)),hard,pool)
    return geo,ref,front,bank,d,co,pre

def ingest(packet,d,buff,prepared,geo,ref,front,bank):
    assert len(packet)==len(buff)+1 or (not buff and len(packet)==START+1)
    buff.extend(packet[len(buff):])
    t=len(buff)-1
    y=np.array(buff)
    if t==START:
        mass=mass_estimate(y[1:],bank)
        feed=ff(geo,ref,mass,front[-1])
        d.update(u=np.vstack([front,feed[:P-START+1]]),base=feed[P-START+1:],m0=np.asarray(mass))
    d["obs"]=y
    return assimilation(y[1:],prepared)

def one_clock(known,prefix,kind,W=None,pool=None,variant=None):
    q,path,rise,probe=known
    hard=kind=="hard"
    now=time.perf_counter
    t0=now()
    geo,ref,front,bank,d,co,prepared=prior_context(q,path,rise,probe,hard,pool)
    times=[(now()-t0)*1e3]
    packs=[];buf=[]
    for t in range(START,P+1):
        mark=now()
        # Receive only the next telemetry, never inspect a later row in this call.
        obs=prefix[:t+1]
        pack=ingest(obs,d,buf,prepared,geo,ref,front,bank)
        packs.append(pack)
        if t<P:
            prepared=observer(geo,co,d["u"][:t+1],np.stack([u["z"]for u in pack]),hard,pool)
        else:
            features=encode(d,packs)if W is not None else compact(packs)
            z,j=decide(features,kind,W)
            split=now()
            solution=plan_rate(d,geo,co,z,j,hard,**(variant or {}))
            gate=np.isfinite(solution["action"]).all()
            planned=solution["action"].copy()if gate else EMPTY.copy()
        times.append((now()-mark)*1.e3)
    total=np.array(times)
    # Counterfactual software watchdog: deadline miss at any online stage maps to baseline.
    # ELAPSED is measured; actual communication, polling jitter and dispatch are not simulated.
    late=bool(total[1:].max()>50.)
    return dict(**solution,z=z,mode=np.asarray(j),ms=total,last_update_ms=(split-mark)*1.e3,
                late=late,actual=EMPTY.copy()if late else planned),d

def warmup(seed=4014306):
    ratefn()
    d,*_=hidden_init(seed,0,"memory",0)
    one_clock((d["q"],*blueprint(seed,0),0),d["obs"],"smooth")

def compare_packets(got,d):
    for k in ("q","goal","xyz","prepare_goal","u","obs","base","m0"):
        np.testing.assert_allclose(got[k],d[k],rtol=1.e-10,atol=1.e-10)
