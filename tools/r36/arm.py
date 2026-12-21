"""P11 PiPER-H + heterogeneous lagged actuators. Free-space *external wrench* simulation only."""
from common import *
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
import mujoco as mj
import p11_arm_sim as arm

ARMS=("hold","lever","static","sense")
N=1024
CAP=np.array([12.,21.,14.,4.,4.,3.])
KP=np.array([90.,130.,98.,20.,18.,12.])
KD=np.array([6.,10.,6.,.9,.7,.45])

@lru_cache(None)
def model(mass):
    return arm.model(arm.assets(DATA/"h",False),mass)

def jac(m,d,j):
    mj.mj_jac(m,d,j,None,arm.tcp(d),m.body("link6").id)

def menu(m,q,force,rng):
    d=mj.MjData(m);d.qpos[:]=q;mj.mj_forward(m,d)
    start=arm.tcp(d).copy();J=np.zeros((3,6))
    r=rng.normal(size=(63,6))
    z=q+.1*r/np.linalg.norm(r,axis=1,keepdims=True)
    bank=np.vstack([q,z])
    info=[];lever=[];static=[];ids=[]
    for i,p in enumerate(bank):
        d.qpos[:]=p;mj.mj_forward(m,d)
        if np.linalg.norm(arm.tcp(d)-start)>.04:continue
        jac(m,d,J)
        a=J.T@force
        info.append(a@a/(force@force))
        lever.append(max(abs(a)/CAP))
        static.append(max(abs(d.qfrc_bias-a)/CAP))
        ids.append(i)
    lo=int(np.argmin(lever));s=int(np.argmin(static))
    both=int(np.argmin(np.where(np.asarray(info)>=info[0],static,np.inf)))
    pick=np.array([0,lo,s,both])
    return bank[np.array(ids)[pick]],np.column_stack([info,lever,static])[pick]

def execute(m,q,goal,F,theta):
    d=mj.MjData(m);d.qpos[:]=q;mj.mj_forward(m,d)
    J=np.zeros((3,6));Kp,Kd,tau,friction=theta
    applied=d.qfrc_bias.copy()
    init=arm.tcp(d).copy()
    peaks=np.zeros(6);over=0;worst=0.;hold=0.;travel=0.;tail=0.;heat=np.zeros(6)
    ref=q.copy();err=0.
    # Exogenous wrench is identical in every arm. Duty is the actuator burden, not achieved pull.
    for t in range(700):
        f=min(1.,max(0.,(t-250)/120.)) if t<550 else 0.
        h=min(1.,t/250.);r=h*h*(3-2*h)
        mj.mj_step1(m,d);jac(m,d,J)
        ref=q+(goal-q)*r
        ext=J.T@(F*f)
        # A delayed servo with model gravity and the prescribed wrench schedule.
        demand=Kp*(ref-d.qpos)-Kd*d.qvel+d.qfrc_bias-ext
        use=abs(demand)/CAP
        over+=int(use.max()>1.)
        worst=max(worst,float(use.max()))
        if 400<=t<550:hold=max(hold,float(use.max()))
        target=np.clip(demand,-CAP,CAP)
        applied+=(target-applied)*(1.-np.exp(-.001/tau))
        d.qfrc_applied[:]=applied+ext-friction*np.tanh(d.qvel/.05)
        peaks=np.maximum(peaks,abs(applied)/CAP)
        heat+=np.square(applied/CAP)*.001
        travel=max(travel,float(np.linalg.norm(arm.tcp(d)-init)))
        err+=float((d.qpos-ref)@(d.qpos-ref))
        if t>=550:tail=max(tail,float(np.linalg.norm(d.qvel)))
        mj.mj_step2(m,d)
    check(np.isfinite(d.qpos).all() and d.time>.699,"unstable")
    return np.array([worst,hold,peaks.max(),over/700,np.sqrt(err/4200)*1000,travel*1000,tail,heat.max()])

def block(first):
    path=DATA/"arm"/f"{first}.npz"
    digest=sha(Path(__file__))
    if path.exists():
        with np.load(path) as d:
            check(d["code"].item()==digest,"old arm data")
            return d["result"]
    out=[]
    for k in range(first,first+16):
        rng=np.random.default_rng([361490,k])
        q=rng.uniform([-.36,.21,-.85,-.4,-.52,-.3],[.36,.68,-.34,.4,-.12,.3])
        direction=rng.normal(size=3)
        F=direction/np.linalg.norm(direction)*rng.uniform(5.,16.)
        theta=(KP*rng.uniform(.8,1.2,6),KD*rng.uniform(.8,1.2,6),rng.uniform(.002,.008,6),rng.uniform(.012,.055,6))
        state=rng.bit_generator.state
        pair=[]
        for mass in (0.,.30):
            rng.bit_generator.state=state
            m=model(mass);goals,base=menu(m,q,F,rng)
            cache={};result=[]
            for g,b in zip(goals,base):
                key=g.tobytes()
                if key not in cache:cache[key]=execute(m,q,g,F,theta)
                result.append(np.r_[b,cache[key]])
            pair.append(result)
        out.append(pair)
    out=np.array(out)
    check(np.isfinite(out).all(),"nonfinite arm metrics")
    save(path,result=out,code=np.array(digest))
    return out

def main():
    verify();(DATA/"arm").mkdir(exist_ok=True)
    check(mj.__version__=="3.3.0","P11 dependency")
    arm.verify_physics(arm.assets(DATA/"h",False),RUN/"tmp")
    with ProcessPoolExecutor(int(os.getenv("AS_WORKERS",14))) as ex:
        v=np.concatenate(list(ex.map(block,range(0,N,16))))
    check(v.shape==(N,2,4,11),"arm shape")
    check(np.all(v[:,:,3,0]>=v[:,:,0,0]) and np.all(v[:,:,2,2]<=v[:,:,0,2]),"menu")
    labels="info lever predicted_static demand_max demand_hold applied_max clipped_fraction rms_mrad excursion_mm release_max_rad_s duty_squared_s".split()
    out={}
    for j,tag in enumerate(("free","payload")):
        tab={}
        for i,k in enumerate(ARMS):
            x=v[:,j,i];step=x[:,3]-v[:,j,0,3]
            boot=np.random.default_rng(3697)
            ci=np.quantile(np.concatenate([step[boot.integers(N,size=(200,N))].mean(1) for _ in range(50)]),[.025,.975])
            tab[k]=dict(**dict(zip(labels,x.mean(0).tolist())),demand_gain=float(-step.mean()),diff95=ci.tolist(),
                lower=int((step< -1e-8).sum()),higher=int((step>1e-8).sum()),clipped=int((x[:,6]>0).sum()),
                info_lower=int((x[:,0]<v[:,j,0,0]-1e-12).sum()),over_40mm=int((x[:,8]>.04*1000).sum()))
        out[tag]=tab
    report("arm",parents=N,paired_loads=[0,.30],episodes=N*8,steps=700,results=out)
if __name__=="__main__":main()
