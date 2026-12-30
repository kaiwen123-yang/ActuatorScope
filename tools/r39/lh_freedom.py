"""Open all 40 x 6 command coordinates. Timing and effort limits remain separate.
One extended-direction audit is registered after the first pair of cohorts.
"""
from lh_space import *
from dx_hnoise import draw_scenarios,with_noise
from dx_switch import select_shift
from jx_control import DESIGN_NOISE
from jx_episode import clip_command
GRID_FILES=SPACE_FILES+("lh_freedom.py","mx_lhmulti.py",DIR/"lhmulti/summary/done.json")
GRID_NAMES=("stay","margin","wide","margin7","free","free7","free_track","smooth","smooth7","tail",
            "early","early7","blind","blind7")
C_ROOT=4040031
@lru_cache(None)
def all_steps():
    s=(SRC/"dx_activeqp.cpp").read_text()
    assert s.count("W=48,K=72")==1
    s=s.replace("W=48,K=72","W=240,K=240")
    flags=["-O3","-std=c++17","-march=native","-fopenmp-simd","-mprefer-vector-width=512","-fPIC","-shared"]
    root=DIR.parent/"kernel";root.mkdir(exist_ok=True,parents=True)
    final=root/("lhall"+hashlib.sha256((s+str(flags)).encode()).hexdigest()[:20]+".so")
    with (root/"lh_build.lock").open("a")as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        if not final.exists():
            temp=final.with_suffix(f".stage{os.getpid()}")
            sp.run(["g++",*flags,"-x","c++","-","-o",str(temp)],input=s,text=True,check=True)
            temp.replace(final)
    fn=ct.CDLL(str(final)).active_direction;fn.restype=ct.c_int;fn.argtypes=active_fn().argtypes
    return fn

def origin(s,m,w,seed,i):
    env=init_world(s,seed,i,2);a=controller(s,m,w)
    cmd=[]
    try:
        for k in range(25):
            y=env.sensed(k)
            if not k:a.start_step(y,s[0]["d"]["m0"],s[3])
            if k<20:a.past_xy.append(a.geom.terms(y[:6])[4][:2].copy())
            u=a.step(k,y)[0];cmd.append(u)
            if k==19:packet=seal(a)
            if k==23:
                # Hold the latest legal packet once. Never query the later one.
                proof=np.vstack([*a.signals,a.signals[-1]])
                h0=int(select_shift(proof[...,:52],m[2]))
            if k<24:env.advance(k,u)
    finally:env.reset_parameters()
    return packet,h0,a.infer(m[2]),reading(a),np.stack(cmd)
def grids(packet,m,h):
    v=candidates(packet[0],m[1]["fuse"],m[3],HYPOTHESES[h])[0]
    worlds=[with_noise(v,noise)for noise in draw_scenarios(44,seed=DESIGN_NOISE,count=3)]
    # The first three worlds are identical to the old legal design noise.
    b=np.ascontiguousarray(np.eye(44)[:,4:44])
    result=[]
    for w in worlds:
        items=[linearise(dict(w,basis=np.ascontiguousarray(b[:,t:t+8])))for t in range(0,40,8)]
        for z in items[1:]:np.testing.assert_array_equal(z["output"],items[0]["output"])
        result.append(dict(items[0],G=np.concatenate([z["G"]for z in items],-1)))
    return result

def solve_grid(info,prefix,form,objective=0.):
    base=info[0]["output"]
    scale=motion_scales(dict(y=base))[:6]
    if form=="old":
        basis=np.hstack(basis_set())[4:]
        fn=wide_fn(144)
    else:
        fn=all_steps()
        basis=np.eye(40)
        if form=="smooth":
            mid=np.arange(40)
            basis=np.maximum(0.,1.-abs(mid[:,None]-mid[None,:])/3.)
            basis/=basis.sum(1,keepdims=True)
        if form!="early":basis[0]=0.
        if form=="tail":basis[:11]=0.
    rows=[]
    for q in info:
        g=q["G"].reshape(30,40,6)
        J=np.einsum("ntj,tk->nkj",g,basis)*scale
        J=J.reshape(30,-1)
        size=np.linalg.norm(J,axis=-1)
        use=size>1.e-10
        use[PEAK[q["output"][PEAK]+DRY<prefix[1]]]=False
        assert use[:4].all()
        rows.append(J[use]/size[use,None])
    A=np.ascontiguousarray(np.vstack(rows))
    cost=np.ascontiguousarray(rows[0][:2].mean(0))
    x=np.zeros(A.shape[1]);meta=np.zeros(4);rhs=np.zeros(len(A))
    rc=fn(len(A),A.ctypes.data,rhs.ctypes.data,cost.ctypes.data,.16,objective,256,x.ctypes.data,meta.ctypes.data)
    motion=np.zeros((44,6))
    if not rc and np.max(A@x)<0.:
        a=basis@x.reshape(-1,6)
        motion[4:]=a*scale/max(abs(a).max(),1.)
    assert not motion[:4].any()
    return motion
def offers(s,m,w,seed,i):
    packet,h0,h,latest,cmd=origin(s,m,w,seed,i)
    prefix=packet[1];cache={};records=[];raw=[];gains=[]
    for label in (h,h0,0):
        if label not in cache:cache[label]=grids(packet,m,label)
    for name in GRID_NAMES:
        label=0 if name.startswith("blind")else h0 if name.startswith("early")else h
        info=cache[label][:7 if name.endswith("7")else 3]
        if name=="stay":a=np.zeros((44,6));r=0.
        else:
            form="old" if name in ("margin","wide","margin7","blind","blind7")else name.replace("7","").split("_")[0]
            d=solve_grid(info,prefix,form,.75 if name in ("wide","free_track")else 0.)
            a,r=evaluate_ray(info,prefix,d)
        records.append(a);gains.append(r)
        trace,vals=virtual(info[0]["estimate"],a)
        raw.append((intervals(trace),extend(vals,prefix)))
    return dict(moves=np.stack(records),gain=np.array(gains),trace=np.stack([v[0]for v in raw]),
                values=np.stack([v[1]for v in raw]),cmd=cmd,obs=latest[0],hidden=latest[1],hyp=h,
                prior=prefix[0],past=prefix[1],early=h0)
def execute_early(s,m,w,seed,i,rep,sub,move):
    # Copy the KV inner loop with one earlier command commitment. No changes before k=23.
    env=init_world(s,seed,i,sub,rep);agent=controller(s,m,w,geometry=False)
    frames=[];sent=[];clip=[];sig=[];est=[]
    try:
        for k in range(64):
            y=env.sensed(k)
            if k==0:agent.start_step(y,s[0]["d"]["m0"],s[3])
            if k==23:agent.ctrl.pi.preview[23:63]+=move[4:]
            u,f,t,flag=agent.step(k,y)
            frames.append(env.advance(k,u));sent.append(u);clip.append(flag);sig.append(t);est.append(f)
    finally:env.reset_parameters()
    v=np.vstack(frames);cmd=np.stack(sent)
    assert abs(np.diff(cmd,axis=0)).max()<.02500001 and abs(cmd-agent.ref["q"]).max()<.12000001
    q=evaluate_contact(agent.ref,(v,np.array(sig),np.r_[False,clip[:-1]],np.zeros(64),cmd))
    return dict(cmd=cmd,y=np.r_[q,rms(np.array(est)-v[::50,50])])
