"""Independent P19 RK4. Matched 20 ms decisions, common prefix, finite interventions."""
from common import *
import p19_bench as sim
import p19_reference as ref
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache

N=2048
TAGS=["nominal","heavy","external"]
MODES=["fine","coarse","reset","unseen_memory","mechanical_prior","drive_prior","wrong_clock","both_prior","all_prior"]
def jobs():return [(mode,j) for mode in TAGS for j in range(0,N,32)]

def integrate(engine,state,p,m,e,u,steps):
    return sim.rollout(engine,state,p,m,e,u,np.zeros(u.shape[:2]),steps)
def run(job):
    tag,first=job
    f=DATA/"oracle"/f"{tag}-{first}.npz"
    if f.exists():
        with np.load(f) as z:
            if z["digest"].item()==sha(Path(__file__)):return z["value"]
    seed=361401 if tag!="external" else 361402
    sim.SEEDS["dev"]=(seed,N)
    a=sim.batch("dev",first)
    # One drive version per independent parent. Same parent+version for all interventions.
    sel=np.arange(32)*8+((first+np.arange(32))//4)%8
    orig,p,m,ext,refq=[a[k][sel].copy() for k in ("u","params","mech","external","ref")]
    if tag!="nominal":p[:,4]*=1.65
    if tag=="external":
        m[:,0]*=1.4;m[:,1]*=1.4;ext[:,277:339]+=.23*np.where(np.arange(32)%2,1.,-1.)[:,None]
    rng=np.random.default_rng([seed,first,8])
    # Continuous 400 ms drive before observed 240 ms. Observation begins mid-trajectory.
    t=np.arange(400)[None]
    pre=(orig[:,:1]+rng.uniform(.035,.18,(32,1))*np.sin(t*rng.uniform(.01,.055,(32,1))))
    u=np.column_stack([pre,orig]);load=np.column_stack([np.zeros_like(pre),ext[:,:240]])
    lib=ref.build(RUN/"tmp/phys",True)
    full=integrate(lib,sim.initial(u),p,m,load,u[:,None],64)[1]
    def replay(pp,mm,u0=orig):
        return integrate(lib,sim.initial(u0),pp,mm,load[:,400:],u0[:,None],16)[1][:,0]
    last=full[:,0].copy()
    # Same held command and reference for all candidate sets.
    plans=np.tile(refq[:,None,::20].repeat(20,axis=2),(1,7,1))
    plans[:,:,:20]+=np.array([0.,-.012,.012,-.025,.025,-.05,.05])[None,:,None]
    def future(x,pp,mm,n):
        y,_,aux=integrate(lib,x,pp,mm,ext[:,240:],plans,n)
        err=np.sqrt(np.mean((y[...,4]-refq[:,None])**2,2))*1e3
        amp=abs(y[...,2]).max(2);torque=abs(y[...,3]).max(2)
        cost=err+2*amp+2*torque+10*aux[...,2].mean(2)
        return np.stack([cost,err,amp,torque],-1)
    target=future(last,p,m,64)
    pm=p.copy();pm[:,4]=.006;pm[:,15]=1.
    mm=m.copy();mm[:,0:2]=[160.,.28];mm[:,2]=0.
    pd=p.copy();pd[:,7]=2.;pd[:,10:13]=[.45,12.,5000.]
    allp=pm.copy();allp[:,[7,10,11,12]]=pd[:,[7,10,11,12]]
    shift=orig.copy();shift[:,2:]=orig[:,:-2]
    args=[(last,p,m),(replay(p,m),p,m),(sim.initial(orig[:,-1:]),p,m),
          (last,pm,mm),(last,pd,m),(replay(p,m,shift),p,m),(last,allp,mm),(replay(allp,mm),allp,mm)]
    candidates=[target]+[future(*v,16) for v in args]
    check(len(candidates)==len(MODES),"modes")
    c=target[:,:,0];v=[]
    for y in candidates:
        real=c[np.arange(32),y[:,:,0].argmin(1)]
        v.append(np.stack([c[:,0]-c.min(1),real-c.min(1),
             np.abs(y[:,:,0]-c).mean(1),
             np.abs(y[:,1:,0]-y[:,:1,0]-c[:,1:]+c[:,:1]).mean(1),
             np.abs(y[:,:,3]-target[:,:,3]).mean(1),
             (target[:,:,3]-y[:,:,3]).max(1),
             (target[:,:,2]-y[:,:,2]).max(1)],1))
    z=np.stack(v,1)
    check(np.isfinite(z).all(),"finite")
    save(f,value=z,digest=np.array(sha(Path(__file__))))
    return z

def main():
    verify()
    (DATA/"oracle").mkdir(exist_ok=True)
    ref.build(RUN/"tmp/phys",True)
    packs={}
    with ProcessPoolExecutor(int(os.getenv("AS_WORKERS",14))) as ex:
        blocks=list(ex.map(run,jobs()))
    for i,tag in enumerate(TAGS):
        v=np.concatenate(blocks[i*N//32:(i+1)*N//32])
        check(len(v)==N and not v[:,0,1:].any(),"oracle")
        result={}
        for k,mode in enumerate(MODES):
            u=v[:,k]
            result[mode]=dict(zip(["room","regret","cost_mae","effect_mae","peak_shaft_mae_Nm",
                    "avg_worst_shaft_under_Nm","avg_worst_i_under_A"],u.mean(0).tolist()))
            result[mode].update(harmed_gt1=int((u[:,1]>1).sum()),p95_regret=float(np.percentile(u[:,1],95)))
        packs[tag]=result
    report("oracle",sets=packs,independent=2*N,paired_nominal_heavy=True,parents_per_view=N,actions=7)
if __name__=="__main__":main()
