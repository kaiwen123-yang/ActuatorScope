"""Frozen reserve-policy postmortem. Diagnostics only, no action is reselected."""
from common import *
import reserve26 as j, hold26 as hh, dual26 as h, sense26 as s
import engine26 as e, tether26 as w, drop26 as dr, control26 as p, validate26 as v
import sys
from concurrent.futures import ProcessPoolExecutor
ROOT=e.ROOT/"post"
ROOT.mkdir(exist_ok=True)
def sig():
    return np.array([sha(Path(__file__)),*j.sig(),sha(v.ROOT/"joint.npz"),sha(j.ROOT/"input.npz")])

def replay(sim,params,cmd,axis,sub):
    u=np.vstack([cmd[:3100],np.repeat(cmd[3099:3100],8000,0),cmd[3100:]])
    wire=np.r_[axis,w.KSPRING,w.DAMPING]
    normal=sim.run(params,u,sub,wire=wire)
    point=normal[11099]
    packets=np.zeros((2,13))
    packets[0]=np.r_[point[45],np.rint(point[:6]/.0005)*.0005,np.rint(point[24:30]/.01)*.01]
    lookup=dr.response(sim,cmd,packets,5)
    sudden=sim.run(params,np.vstack([u[:11100],lookup[3100:]]),sub,wire=wire,release=11100)
    np.testing.assert_array_equal(normal[:11100],sudden[:11100])
    return np.stack([hh.longscore(sim,y,axis) for y in (normal,sudden)])

def trial(i):
    path=ROOT/f"{i:03d}.npz"
    origin=j.ROOT/path.name
    code=np.array([*VERSION,sha(origin)])
    if path.exists():
        check(np.array_equal(np.load(path)["sig"],code),"replay")
        return
    mass,q,axis,teacher,hist,_=s.parent(j.SEED,i)
    sim=e.Simulator(mass,q)
    cmd=p.candidates(sim,axis,j.SEED,i)[0]
    with np.load(v.ROOT/"joint.npz") as a:
        check(np.array_equal(a["sig"],v.artifact()),"scales")
        spans=np.stack([a[view+"_B"] for view in ("clean","burst","stale")]).max(0)
    center=[];worlds=[];details=[]
    with np.load(j.ROOT/"input.npz") as z,np.load(origin) as logged:
        for k,seed in enumerate(SEEDS):
            key=f"B_{seed}"
            ix=logged["selected_"+key][2,1]
            check(ix>=0,"no accepted action")
            theta=z[key][i].reshape(2,6)
            c0=replay(sim,theta,cmd[ix],axis,2)
            center.append(c0)
            states=[]
            for a in range(12):
                bounds=s.D[a]
                for sign in (-1,1):
                    param=theta.copy()
                    param.flat[a]=np.clip(param.flat[a]+spans[k,a]*sign,-bounds,bounds)
                    # The witness is a single axis at a time. Other 11 stay at their predicted center.
                    states.append(replay(sim,param,cmd[ix],axis,2))
            worlds.append(states)
            true=logged[key][2,1]
            if not w.feasible(true).all():
                t4=replay(sim,teacher,cmd[ix],axis,4)
                np.testing.assert_allclose(t4,true,atol=1.e-9,rtol=1.e-9)
                samples=[logged["pred_"+key][2,1,:,:16],c0,replay(sim,theta,cmd[ix],axis,4),
                     replay(sim,teacher,cmd[ix],axis,2),t4,replay(sim,teacher,cmd[ix],axis,8)]
                details.append(dict(seed=seed,plan=int(ix),lateral_mm=[a[:,8].max() for a in samples],
                           speed=[a[:,13].max() for a in samples],
                           parameter_error_ratio=(abs(theta-teacher).flatten()/spans[k]).tolist()))
    save(path,sig=code,center=np.array(center),worlds=np.array(worlds),detail=np.array(json.dumps(details)))

def score():
    files=[np.load(ROOT/f"{i:03d}.npz") for i in range(j.N)]
    check(all(np.array_equal(a["sig"][:-1],VERSION) for a in files),"run")
    central=np.stack([a["center"] for a in files])
    scenarios=np.stack([a["worlds"] for a in files])
    check(scenarios.shape==(96,3,24,2,16) and np.isfinite(scenarios).all(),"sampled set")
    source=np.load(j.ROOT/"scores.npz")["team_B_reserve"].transpose(1,0,2)
    failed=source[...,1]==0
    check(failed.sum()==4,"reference outcomes")
    def diagnostic(drop):
        return dict(flagged=int(drop.sum()),detected=int((drop&failed).sum()),
                lost_success=int((drop&~failed).sum()),retained_N=np.where(drop,0.,source[...,0]).mean())
    detail={str(i):json.loads(a["detail"].item()) for i,a in enumerate(files) if a["detail"].item()!="[]"}
    out={}
    for extra in (False,True):
        a=~j.allowed(central,extra).all(2)
        b=~j.allowed(scenarios,extra).all((2,3))
        out[str(extra)]=dict(center=diagnostic(a),coordinate=diagnostic(a|b))
    report("e26k",groups=out,details=detail,parents=j.N,perturbations=24,
      paths=["fitted_2s_0.5","fitted_10s_0.5","fitted_10s_0.25","teacher_10s_0.5","teacher_10s_0.25","teacher_10s_0.125"])
if __name__=="__main__":
    verify();VERSION=sig();e.compile_engine()
    if sys.argv[1]!="score":
        with ProcessPoolExecutor(int(os.getenv("AS_WORKERS",19))) as pool:
            for i,_ in enumerate(pool.map(trial,range(j.N))):
                if (i+1)%8==0:print("audited",i+1,flush=True)
    score()
