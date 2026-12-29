"""Paired developmental conditions. Only q, i, geometry, commands and filter outputs are inference inputs."""
from dx_challenge import *
BLOCK_CH=8
KEEPNAMES=("x","prior","baseline")

def emit(first,out):
    data=[];targets=[]
    for i in range(first,first+BLOCK_CH):
        obs,labels=challenge(i)
        data.append(obs);targets.append(labels)
        print(i,flush=True)
    x=pack(data);y=pack(targets)
    assert set(x)==set(KEEPNAMES)
    assert all(np.isfinite(t).all()for t in (*x.values(),*y.values()))
    assert x["x"].shape==(BLOCK_CH,len(B_CASES),LC,NREAD+NFILT)
    assert abs(x["x"][:,:,0,NREAD+34:NREAD+40]).max()<9.99
    save(out/"legal.npz",**{k:v.astype("f")for k,v in x.items()})
    save(out/"target.npz",**{k:v.astype("f")for k,v in y.items()})
    result(dict(first=first,n=BLOCK_CH,trajectories=len(B_CASES)*BLOCK_CH,
            verified_prefix=4*BLOCK_CH,reference_checks=min(BLOCK_CH,max(0,16-first))))

def stats(out):
    targets=[]
    for i in range(0,CH_N,BLOCK_CH):
        with np.load(dep(f"p{i}")/"target.npz")as rec:targets.append(dict(rec))
    f=np.concatenate([t["y"][:,:,:,0] for t in targets]).astype(float)
    q=np.concatenate([t["quality"]for t in targets]).astype(float)
    d=f[:,B_CASES.index("higher"),CH_AT]-f[:,B_CASES.index("lower"),CH_AT]
    assert (d>=0.).all()
    tab=[]
    for i,name in enumerate(B_CASES):
        a=f[:,i]
        tab.append(dict(group=name,parents=len(a),peak_max=q[:,i,:,2].max(),
             mean_force_slide=a[:,FOCUS].mean(),peak_mean=q[:,i,:,2].max(1).mean(),
             clipped=int(q[:,i,:,0].any(1).sum()),saturated=int(q[:,i,:,1].any(1).sum()),
             no_contact=int((q[:,i,:,2].max(1)==0.).sum())))
    export(out/"conditions.csv",tab)
    result(dict(seed=CH_SEED,n=CH_N,cases=B_CASES,programs=C_DRIVER,reference_verified=16,
        indistinguishable_pairs=CH_N,prefix_tests=4*CH_N,packet_ms=CH_AT*50,samples=int(f.size),
        alternative=ALT_S,surface_jump_mm=1.5,mae_lower_bound=float(d.mean()*.5),
        rms_lower_bound=float(np.sqrt(np.mean(d*d))*.5),nonzero=int((d>0.).sum())))

def plan():
    verify_graph("dxservotune",True)
    jobs={f"p{i}":Task("mx_dxchallenge.py",(i,),files=CH_FILES)for i in range(0,CH_N,BLOCK_CH)}
    jobs["summary"]=Task("mx_dxchallenge.py",("summary",),tuple(jobs))
    return jobs
if __name__=="__main__":
    out=Path(os.environ["MX_OUT"]);tag=sys.argv[1]
    if tag=="summary":stats(out)
    else:emit(int(tag),out)
