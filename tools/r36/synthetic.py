"""Heterogeneous dual-inertia development family. CPU reference only, no K fitted priors."""
from common import *
import sys
from concurrent.futures import ProcessPoolExecutor
from scipy.linalg import expm

def matrix(Ja,J,k,c,ba,bl,kt,kp,kd,alpha,beta):
    return np.array([[0,1,0,0,0,0],
        [-k/Ja,-(ba+c)/Ja,k/Ja,c/Ja,kt/Ja,0],
        [0,0,0,1,0,0],[k/J,c/J,-k/J,-(bl+c)/J,0,0],
        [-alpha*kp/kt,-alpha*kd/kt-beta,0,0,-alpha,alpha*kp/kt],
        [0,0,0,0,0,0]],float)

def check54():
    rows=[]
    for load in (.004,.006):
        M=matrix(.0008766,load,160.,.28,.01,.02,.60,20.,.05,2000.,100.)
        cut=expm(.02*M)@np.array([0,0,0,0,0,.01])
        check(round(np.rad2deg(cut[0]),1)==.3,"quantizer")
        J=[]
        for d in (4,5,6):
            x=cut.copy();P=expm(.001*M)
            q=[]
            for t in range(200):
                x[5]=-.001*d if t<20 else 0
                x=P@x;q.append(x[2])
            J.append(float(np.linalg.norm(q)*1000/np.sqrt(200)))
        rows.append(J)
    np.testing.assert_allclose(rows,[[3.736993,3.745231,3.800984],[3.495555,3.437530,3.429402]],rtol=0,atol=1.e-6)
    return rows

def block(job):
    tag,seed,n=job
    path=DATA/"syn"/f"{tag}_{seed:03d}.npz"
    rng=np.random.default_rng([3610721,seed,dict(S=1,dev=2,shift=3)[tag]])
    U=lambda a,b:rng.uniform(a,b,n)
    # Independent continuous trajectory, hidden 24 events before first available point.
    shift=tag=="shift"
    par=np.stack([U(.0008,.002),U(.003,.013)*(1.6 if shift else 1),
        U(80,200)*(1.35 if shift else 1),U(.16,.45),U(.01,.05),U(.01,.06),
        U(.35,.95),U(10,32),U(.12,.38),U(650,1950),U(0,120)],1)
    P=np.stack([expm(.001*matrix(*p))[:5] for p in par])
    k=par[:,2];c=par[:,3]
    T=72;hold=20
    t=np.arange(T)[None]*hold*.001;w=U(2,16)[:,None]
    goal=U(.015,.16)[:,None]*np.sin(w*t+U(-3,3)[:,None])+U(.003,.03)[:,None]*np.sin(w*2.3*t)
    goal+=np.where(np.arange(T)[None]>=rng.integers(25,67,(n,1)),U(-.05,.05)[:,None],0)
    vel=U(1.0,8.0)*.001;lag=rng.integers(1,6,n)
    filt=U(.18,.95);drag=U(0,.00004)/par[:,0]
    states=np.zeros((n,6));obs=[];last=np.zeros(n);rec=[]
    for h in range(T):
        if h==60: initial=(states.copy(),last.copy())
        for tick in range(hold):
            target=np.where(tick<lag,last,goal[:,h])
            states[:,5]+=np.clip(filt*(target-states[:,5]),-vel,vel)
            states[:,:5]=np.einsum("bij,bj->bi",P,states)
            states[:,1]-=drag*np.tanh(states[:,1]/.06)
        last=goal[:,h];obs.append(states.copy())
    obs=np.asarray(obs).transpose(1,0,2)
    # Three finite interventions, including the base, independently continued for 200 ms.
    def fork(reset=False):
        x=np.repeat(initial[0][:,None,:],3,1)
        if reset:
            x[:,:,1:5]=0.;x[:,:,2]=x[:,:,0];x[:,:,5]=x[:,:,0]
        q=[];amps=[];tor=[]
        for tick in range(200):
            u=goal[:,60+tick//20,None]+(np.array([0.,-.02,.02]) if tick<20 else 0.)
            if tick%20==0:prior=initial[1][:,None] if tick==0 else last
            target=np.where(tick%20<lag[:,None],prior,u)
            x[:,:,5]+=np.clip(filt[:,None]*(target-x[:,:,5]),-vel[:,None],vel[:,None])
            x[:,:,:5]=np.einsum("bij,bkj->bki",P,x)
            x[:,:,1]-=drag[:,None]*np.tanh(x[:,:,1]/.06)
            q.append(x[:,:,2].copy());amps.append(x[:,:,4].copy())
            tor.append(k[:,None]*(x[:,:,0]-x[:,:,2])+c[:,None]*(x[:,:,1]-x[:,:,3]))
            last=u
        Q,I,T=[np.stack(z,2) for z in (q,amps,tor)]
        cost=1e3*np.sqrt(((Q-goal[:,60:70].repeat(20,axis=1)[:,None])**2).mean(2))
        return np.stack([cost,abs(I).max(2),abs(T).max(2)],2)
    truth=fork();cold=fork(True)
    rows=[]
    for j in range(n):
        a=obs[j,24:]
        angle=np.round(a[:,0]/.001)*.001
        current=np.round(a[:,4]/.01)*.01
        clock=np.arange(len(a))*.020
        rows.append(windows(clock,angle[:,None],current[:,None],goal[j,24:,None],
                   np.ones(len(a),bool),np.zeros(len(a)),.021,clock-.019,.02))
    X,A,Y=[np.concatenate([row[i] for row in rows]) for i in range(3)]
    check(all(np.isfinite(v).all() for v in [X,A,Y,truth,cold]),"reference nonfinite")
    save(path,x=X,u=A,y=Y,rec=np.repeat(np.arange(n),len(X)//n),truth=truth,cold=cold,params=par)
    return path

def run():
    verify();values=check54()
    (DATA/"syn").mkdir(exist_ok=True)
    jobs=[(tag,j,128) for tag,r in [("S",96),("dev",16),("shift",16)] for j in range(r)]
    with ProcessPoolExecutor(int(os.getenv("AS_WORKERS",14))) as ex:
        paths=list(ex.map(block,jobs))
    out={}
    for tag in ["S","dev","shift"]:
        files=[p for p in paths if p.name.startswith(tag+"_")]
        x={k:[] for k in ("x","u","y","rec","truth","cold")}
        for j,p in enumerate(files):
            with np.load(p,allow_pickle=False) as a:
                for k in x:x[k].append(a[k]+(128*j if k=="rec" else 0))
        x={k:np.concatenate(v) for k,v in x.items()}
        save(DATA/(tag+".npz"),**x)
        real=x["truth"][:,:,0];cold=x["cold"][:,:,0]
        gap=real[:,0]-real.min(1)
        regret=real[np.arange(len(real)),cold.argmin(1)]-real.min(1)
        out[tag]=dict(parents=len(real),windows=len(x["x"]),oracle_room_mrad=float(gap.mean()),
              changed_gt1=int((gap>1).sum()),cold_state_regret_mrad=float(regret.mean()),
              reset_cost_mae_mrad=float(abs(real-cold).mean()),reset_torque_peak_mae_Nm=float(abs(x["truth"][:,:,2]-x["cold"][:,:,2]).mean()))
    report("S",sets=out,example54=values)
if __name__=="__main__":run()
