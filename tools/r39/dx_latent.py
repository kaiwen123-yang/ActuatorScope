"""Dynamic law transfer and value of evidence that arrives during natural motion.

The synthetic plant and the prediction functions purposely use different speed laws.
Program tags and hidden coefficient draws are never written into the causal feature pack.
"""
from dx_dynamic import *
from dx_mixture import SEL_Y

SLOTS=(14,32)
LEARN_LAWS=("plain","curved")
TEST_LAWS=("rate","play","reversal","loaded")
DEEPFILES=DYNFILES+("dx_latent.py",)
H5=4
ACTIONS5=(2,3,4,5)
def full_true_source(law):
    source0=source()
    old="if(speed[j]>0.) ds=std::clamp(ds,-speed[j],speed[j]);"
    assert source0.count(old)==1
    values={
        "plain":"const double band=speed[j];",
        "curved":"""const double *zeta=par+97;
            const double vdir=ds/(.15+std::abs(ds)), r=va/(zeta[3]+std::abs(va));
            const double band=speed[j]*(1.+zeta[0]*vdir*r+zeta[1]*r*r+zeta[2]*r);""",
        "loaded":"""const double *zeta=par+97;
            const double vdir=std::tanh(4.*ds), r=std::tanh(5.*va);
            const double use=std::tanh(1.2*(i-g0[j]/kt[j]));
            const double band=speed[j]*(1.+zeta[0]*vdir*r-zeta[1]*std::abs(use)+zeta[2]*vdir*use);"""}
    # Here i denotes the motor current already present in the RHS, not the axis index.
    return source0.replace(old,values[law]+"""
            if(speed[j]>0.)ds=std::clamp(ds,-band,band);""").replace(
        "if(asym[j]>0.) ds*=", "if(asym[j]!=0.) ds*=")

@lru_cache(None)
def truthfn(law):return compiled(full_true_source(law),True)

def hidden_case(seed,i,law):
    if law in ("rate","play","reversal"):return actual(seed,i,law)
    q,d,m=draw(seed,i)
    p,r=program(seed,i,"memory")
    rng=np.random.default_rng([seed,i,651])
    p[5]=rng.uniform(.60,1.65,6)
    if rng.random()<.66:
        p[6]=rng.uniform(.0004,.0016,6)
        p[7]=rng.uniform(-.29,.29)+rng.uniform(-.08,.08,6)
    if law=="loaded":
        hidden=[rng.uniform(.22,.36),rng.uniform(.09,.18),rng.uniform(-.13,.13),0.]
    else:
        hidden=[rng.uniform(-.48,.48),rng.uniform(-.15,.15),rng.uniform(-.12,.12),rng.uniform(.025,.18)]
    assert sum(abs(t)for t in hidden[:3])<.8
    obj=Device(q,d,m,(p,r))
    obj.args[0]=np.r_[obj.args[0],hidden]
    obj.addr[0]=obj.args[0].ctypes.data
    obj.fn=truthfn(law)
    return obj

def obtain(seed,i,law,common0):
    """Produce two actual pre-fork trajectories, with zero extra motion up to each cut."""
    geo,ref,front,templates0,xyz,eta=common0
    obj=hidden_case(seed,i,law)
    env=env_for(0,N*50+1)
    a=obj.step(np.repeat(front,50,axis=0),env[:500])
    y=a[50::50,OBS]+eta[1:10]
    from dx_clock import prepare_law
    plan=prepare_law(geo,ref,front,templates0,y)
    b=obj.step(np.repeat(plan["u"][10:P],50,axis=0),env[500:CUT])
    early=np.vstack([a,b])
    measured=list(early[::50,OBS]+eta[:P])
    sent=list(plan["u"][:P])
    portions=[]
    for t in range(P,SLOTS[-1]+1):
        packet=obj.x[OBS]+eta[t];measured.append(packet)
        if t==P:u=plan["u"][-1]
        else:
            raw=plan["base"][t-P-1]+.18*(ref[t*50]-packet[:6])
            u,_=clip_command(raw,sent[-1],geo.q0)
        sent.append(u)
        if t in SLOTS:
            d=dict(q=geo.q0.copy(),obs=np.stack(measured),u=np.stack(sent),m0=plan["m0"],
                   base=plan["base"][t-P:],goal=ref[(t+1)*50::50],
                   changes=law_set(seed,i)[0][list(ACTIONS5)],gain=np.full(4,.18))
            portions.append((d,obj.state(),eta[t+1:N,:6]))
        if t<SLOTS[-1]:obj.step(u,env[t*50:(t+1)*50])
    return portions,obj

def branch_labels(d,obj,s,err=None,end=5):
    # End is the number of 50-ms intervals, including the committed one.
    ys=[];e=env_for(0,PERIOD)
    for a,fb in zip(d["changes"],d["gain"]):
        obj.restore(s);u=d["u"][-1]
        xs=[obj.step(u,e)]
        for k in range(end-1):
            p=obj.x[12:18]
            if err is not None:p=p+err[k]
            ref=d["base"][k]+fb*(d["goal"][k]-p)
            if k<len(a):ref+=a[k]
            u,_=clip_command(ref,u,d["q"])
            xs.append(obj.step(u,e))
        xs.append(obj.step(u,e[:1]))
        v=np.concatenate(xs)
        obs=v[PERIOD::PERIOD];seg=v[:-1].reshape(end,PERIOD,-1)
        data=np.column_stack((obs[:,OBS],obs[:,18:24],obs[:,32:38],obs[:,87:90],seg[:,:,59:71].max(1),
                          rms(seg[:,:,np.r_[24:30,32:38]],1),obs[:,44:47]))
        ys.append(data)
    return np.stack(ys)

def translated(geo,co,d,previous=None):
    # The later estimate reuses ONLY actually received packets through the later fork.
    if previous is None:return filter_bank(d,co,geo,True)[-1]
    z=np.stack([m["z"]for m in previous])
    for n in (18,22,26,30,SLOTS[1]):
        prior=predictions(geo,co,d["u"][:n],z,True)
        step=assimilation(d["obs"][1:n+1],prior)
        z=np.stack([u["z"] for u in step])
    return step

def integrate_profile(geo,co,d,prior):
    costs=np.asarray([a["value"]for a in prior]);j=int(costs.argmin())
    z=prior[j]["z"]
    n=len(d["obs"])-1
    # Force the static baseline to compete: two additional selected-member refinements.
    winner=prior[j]
    for _ in range(2):
        t=anticipate(geo,co,d["u"][:n],z,j,True)
        r=apply_packet(d["obs"][1:],t,HDIMS[j])
        if r["value"]<winner["value"]:winner=r
        z=r["z"]
    info=current_profile(d,co,geo,winner["z"],j)
    return info

def sufficient(info,d):
    G=info["gram"];sig=np.linalg.inv(G+3.*np.eye(4))
    r=info["score"];z=info["z"];j=int(info["mode"])
    mu=info["direct"]
    td=np.diff(d["u"][:-1],axis=0)
    dq=np.diff(d["obs"][:,:6],axis=0)
    vec=np.r_[np.arcsinh(mu),np.arcsinh(r*.5),np.arcsinh(G.ravel()),np.sqrt(np.diag(sig)),
              np.eye(3)[j],np.log1p(info["mismatch"]),np.linalg.norm(info["profile"],axis=0),
              z[49:55].mean(),z[55:61].mean(),z[61:67].mean(),
              np.mean(abs(td))/.004,np.mean(abs(dq))/.004,len(dq)/32]
    assert np.isfinite(vec).all()
    return vec

def tutorial(d,co,geo,info):
    h=len(d["obs"])-1
    par=vector(geo,info["z"],int(info["mode"]),info["gamma"])
    y=[];raw=[];prof=[]
    for act in range(len(d["changes"])):
        inp=np.zeros((5,13))
        inp[0,:6]=d["u"][-1]
        inp[1:,:6]=d["base"][:4]+d["changes"][act,:4]
        inp[1:,6:12]=d["goal"][:4]
        inp[1:,12]=d["gain"][act]
        tape=np.vstack([schedule_open(d["u"][:h]),inp])
        a=roll_dynamic(par,co[:h+5],tape,h+1,72)
        b=a["D"][:,:,67:]
        y.append(a["Y"]);raw.append(b);prof.append(b-a["D"][:,:,:67]@info["profile"])
    return dict(y0=np.stack(y),raw=np.stack(raw),adjusted=np.stack(prof))

def collect(seed,i,law,shared,teach=True):
    contexts,obj=obtain(seed,i,law,shared)
    geo=shared[0];co=compile_geo(contexts[0][0])
    prior=None;records=[]
    for d,s,noise0 in contexts:
        prior=translated(geo,co,d,prior)
        info=integrate_profile(geo,co,d,prior)
        features=sufficient(info,d)
        if teach:
            slopes=tutorial(d,co,geo,info)
            y=branch_labels(d,obj,s,noise0)[:,1:5][:,:,SEL_Y]
            records.append(dict(x=features,err=slopes["y0"]-y,raw=slopes["raw"],adj=slopes["adjusted"],
                                mu=info["direct"],G=info["gram"]))
        else:records.append(dict(x=features,**info))
    return pack(records)
