"""E26G. Simulation-only passive dynamometer release. Fixed pre-release decisions; no device interfaces."""
from common import *
import engine26 as e, control26 as p, score26 as r, replica26 as alt, tether26 as w, sense26 as s
from concurrent.futures import ProcessPoolExecutor
import sys

ROOT=e.ROOT/"exit"
ROOT.mkdir(exist_ok=True)
DELAYS=(1,5,10)
GROUPS=(*p.ROOTS,"stale")
METHODS=("B","plain","gn3","random","nominal","irls")
def sig():return np.array([sha(Path(__file__)),sha(Path(r.__file__)),sha(Path(alt.__file__)),*p.sig()])

def response(sim,cmd,feed,delay):
    # feed contains the last two available packets. No true state, estimated parameters or future response.
    check(feed.shape==(2,13) and delay in DELAYS,"packet")
    if not (feed[0,0]>1 and feed[1,0]<.05*feed[0,0]):return cmd.copy()
    a=s.a
    q=feed[0,1:7]-a.KT*feed[0,7:]/a.K
    # Approximate the balance reference of the now free robot for the last observed configuration.
    g=a.terms(sim.model,sim.data,q,np.zeros(6))[1]
    home=sim.nominal.q0
    balance=q+(g-sim.nominal.gravity)*(1/a.K+1/a.KP)
    at=3100+delay
    u=cmd.copy()
    h=np.clip((np.arange(len(u)-at)-30.)/800.,0,1)
    u[at:]=balance+(home-balance)*(h*h*(3-2*h))[:,None]
    return u

def measure(sim,x,n):
    vals=w.evaluate(sim,x,n)
    jump=x[3100:,42:45]-x[3099,42:45]
    return np.r_[vals,np.linalg.norm(jump,axis=1).max()*1000.]

def replay(sim,theta,cmd,n):
    wire=np.r_[n,w.KSPRING,w.DAMPING]
    raw=sim.run(theta,cmd,4,wire=wire,release=3100)
    y=[measure(sim,raw,n)]
    h=raw[3099:3101]
    packets=np.column_stack([h[:,45],np.rint(h[:,:6]/.0005)*.0005,np.rint(h[:,24:30]/.01)*.01])
    for latency in DELAYS:
        u=response(sim,cmd,packets,latency)
        actual=sim.run(theta,u,4,wire=wire,release=3100)
        np.testing.assert_array_equal(raw[:3100+latency],actual[:3100+latency])
        y.append(measure(sim,actual,n))
    return np.stack(y)

def trial(job):
    tag,i=job
    secondary=tag=="stale"
    base=alt.ROOT/"values_0.02.npz" if secondary else p.ROOT/f"scores_{tag}_0.02.npz"
    path=ROOT/f"{tag}_{i:03d}.npz"
    code=np.array([*CODE,sha(base)])
    if path.exists():
        check(np.array_equal(np.load(path)["sig"],code),"old exit run");return
    root=alt.SEED if secondary else p.ROOTS[tag]
    mass,q,axis,teacher,_,_=s.parent(root,i)
    sim=e.Simulator(mass,q)
    poses,levels=w.make_menu(sim,axis,root,i)
    values={};cache={}
    with np.load(base) as a:
        check(np.array_equal(a["sig"],alt.sig() if secondary else p.sig()),"source")
        for k in METHODS:
            key=k if secondary else "team_"+k
            row=[]
            for idx in a[key][:,i,7].astype(int):
                # An absent choice or a slack line cannot generate a drop signal.
                if idx<0:row.append(np.zeros((4,18)));continue
                if secondary:idx=int(w.TEAM[idx//9])*9+idx%9
                if idx not in cache:
                    cmd=w.schedule(sim,poses[idx//9],axis,levels[idx%9])[0]
                    cache[idx]=replay(sim,teacher,cmd,axis)
                row.append(cache[idx])
            values[k]=np.stack(row)
    save(path,sig=code,**values)

def score():
    groups={}
    for tag in GROUPS:
        data=[np.load(ROOT/f"{tag}_{i:03d}.npz") for i in range(p.N)]
        check(all(np.array_equal(v["sig"][:-1],CODE) for v in data),"code")
        group={}
        for k in METHODS:
            z=np.stack([v[k] for v in data],1)
            check(z.shape==(3,p.N,4,18) and np.isfinite(z).all(),"data")
            if tag!="stale" and k in ("plain","B","gn3"):
                orig=np.stack([np.load(e.ROOT/"long"/f"{tag}_{i}.npz")["team_"+k][:,1] for i in range(p.N)],1)
                np.testing.assert_allclose(z[:,:,0,:17],orig,atol=1e-7,rtol=1e-7)
            table={}
            for j,policy in enumerate(("passive","1ms","5ms","10ms")):
                x=z[:,:,j];ok=w.feasible(x)
                effective=x[:,:,0]*ok
                table[policy]=dict(score_N=effective.mean(),pass_rate=ok.mean(),cases_fail=(~ok).sum(1).tolist(),
                    exited_at_least_once=int((~ok).any(0).sum()),mean_recoil_mm=x[:,:,17].mean(),
                    max_recoil_mm=x[:,:,17].max(),mean_v=x[:,:,13].mean(),max_v=x[:,:,13].max(),
                    v_fail=int((x[:,:,13]>3.5).any(0).sum()),lateral_fail=int((x[:,:,8]>25).any(0).sum()),
                    clip=int((x[:,:,11]>0).any(0).sum()),angle_fail=int((x[:,:,9]>.55).any(0).sum()),
                    effective_by_seed=effective.mean(1).tolist())
            group[k]=table
        groups[tag]=group
    report("e26g",groups=groups,parents_each=p.N,models=METHODS,latencies=DELAYS)

if __name__=="__main__":
    verify();CODE=sig();e.compile_engine()
    if sys.argv[1]!="score":
        jobs=[(tag,i) for i in range(p.N) for tag in GROUPS]
        if sys.argv[1]=="smoke":jobs=jobs[:3]
        with ProcessPoolExecutor(int(os.getenv("AS_WORKERS",17))) as pool:
            for i,_ in enumerate(pool.map(trial,jobs)):
                if (i+1)%16==0:print("exit",i+1,flush=True)
    if sys.argv[1]!="smoke":score()
