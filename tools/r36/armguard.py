"""E24. Matched hold prefix, joint duration, force and actuator stress scenarios. Simulation only."""
from common import *
from concurrent.futures import ProcessPoolExecutor
import sixplant as a, armchoice as b
import sys
ROOT=a.ROOT/"guard24v2"
ROOT.mkdir(exist_ok=True,parents=True)
N=128
SEED=367104
STOPS=(95,145,195)
GAIN=(0.,.125,.25,.5,1.)
# Symmetric sector samples, not a certified enclosure of the twelve parameters.
WORLDS=((1.,0.),(.85,0.),(1.15,0.),(.85,-1.),(.85,1.),(1.15,-1.),(1.15,1.))
NAMES=("hold","full","point","timing","force","all","veto","local","oracle")
def sig():return np.array([sha(Path(__file__)),*b.signature()])
def plans(p,F):
    q=p.q0
    v=np.clip(-(F@p.jac0)*(1/a.KP+1/a.K),-.09,.09)
    v=np.clip(q+v,p.model.jnt_range[:,0]+.01,p.model.jnt_range[:,1]-.01)-q
    r=np.clip((np.arange(b.T)-110)/65.,0,1)
    y=q+np.asarray(GAIN)[:,None,None]*(r*r*(3-2*r))[None,:,None]*v
    check((y[:,:111]==q).all(),"hold prefix")
    return y

def execute(p,cmd,force,stop,sub):
    tr,pos,req,last=p.trajectory(cmd,b.load(force,stop),sub)
    q,w,I,tau=tr[:,2],tr[:,3],tr[:,4],tr[:,5]
    dist=np.linalg.norm(pos-p.tip0,axis=1)*1e3
    rms=np.sqrt((dist@dist)/len(dist))
    tail=np.linalg.norm(w[stop:],axis=1).max()
    peak_i,peak_t=(abs(y).max(0) for y in (I,tau))
    ratio=np.maximum(peak_i/a.IMAX,peak_t/a.CAP)
    clip=(abs(req)>a.CAP).any(1).mean()
    cost=ratio.max()+.015*rms+.025*tail+clip
    exceed=int(np.any((q<p.model.jnt_range[:,0])|(q>p.model.jnt_range[:,1])))
    unit=np.array([.0005,.01])[:,None]
    obs=np.rint(tr[[90,100,105,110]][:,[0,4]]/unit)*unit
    feature=(obs[1:]-obs[:1])/np.array([.001,.05])[:,None]
    return np.r_[cost,ratio.max(),rms,dist.max(),tail,clip,peak_i.max(),peak_t.max(),exceed,
                 peak_i,peak_t,ratio],feature

def pack(p,cmd,force,stop,sub):
    outcomes,prefix=zip(*(execute(p,v,force,stop,sub) for v in cmd))
    for h in prefix[1:]:np.testing.assert_array_equal(prefix[0],h)
    return np.stack(outcomes),prefix[0]

def choose(bank):
    # bank shape [physical scenario, action, metric]. Any veto uses predictions only.
    d=bank-bank[:,:1]
    gain=(-d[:,:,0]).min(0)
    global_ok=(d[:,:,[1,6,7]]<=1e-8).all((0,2))
    local_ok=(d[:,:,9:21]<=1.e-8).all((0,2))
    def best(allowed):
        v=np.where(allowed,gain,-np.inf)
        i=v.argmax()
        return int(i) if v[i]>1e-8 else 0
    return [best(np.ones_like(gain,bool)),best(global_ok),best(local_ok)]

def select(features,pred,prefix):
    # Earliest release vs still loaded only. 145 and 195 are indistinguishable at 110.
    diff=features[None,None]-prefix
    dist=np.log1p(diff**2).sum((2,3,4)).min(0)
    active=dist[1]<dist[0]
    result=[0,len(GAIN)-1]
    if not active:return result+[0]*6,False
    result+=[choose(pred[:1,2])[0],choose(pred[0,1:])[0],
       choose(pred[:3,1:].reshape(-1,len(GAIN),27))[0]]
    result+=choose(pred[:,1:].reshape(-1,len(GAIN),27))
    return result,True

def trial(i):
    dest=ROOT/f"{i:04d}.npz"
    if dest.exists():
        check(np.array_equal(np.load(dest)["sig"],sig()),"old trial")
        return
    q,F,delta=a.sample(SEED,i)
    true_scale=np.random.default_rng([SEED,775,i]).uniform(.85,1.15)
    out=[];preds=[];choices=[];det=[]
    for load in a.LOADS:
        nominal=a.Plant(load,q,np.zeros((2,6)))
        cmd=plans(nominal,F)
        simulations=[];patterns=[]
        for factor,sign in WORLDS:
            par=sign*np.array([[.18]*6,[.30]*6])
            p=a.Plant(load,q,par)
            batch=[];obs=[]
            for stop in STOPS:
                if stop==95:
                    z,h=execute(p,cmd[0],F*factor,stop,2)
                    obs.append(h)
                    # This shape-only placeholder is never scored or used for candidate choices.
                    batch.append(np.tile(z,(len(cmd),1)))
                else:
                    z,h=pack(p,cmd,F*factor,stop,2)
                    batch.append(z);obs.append(h)
            np.testing.assert_array_equal(obs[1],obs[2])
            simulations.append(batch);patterns.append(obs[:2])
        pred=np.array(simulations)
        oracle=a.Plant(load,q,delta)
        truth=[];pick=[];active=[]
        for stop in STOPS:
            row,view=pack(oracle,cmd,F*true_scale,stop,4)
            selection,flag=select(view,pred,np.array(patterns))
            truth.append(row);active.append(flag);pick.append(selection+[int(row[:,0].argmin())])
        np.testing.assert_array_equal(pick[1][:-1],pick[2][:-1])
        out.append(truth);choices.append(pick);det.append(active);preds.append(pred[:,1:])
    check(np.isfinite(out).all() and np.isfinite(preds).all(),"six dynamics")
    save(dest,sig=sig(),truth=np.array(out),picks=np.array(choices),detected=np.array(det),
         scenarios=np.array(preds),true_scale=np.array(true_scale))

def score():
    z=[np.load(ROOT/f"{i:04d}.npz") for i in range(N)]
    check(all(np.array_equal(x["sig"],sig()) for x in z),"receipt")
    truth,picks,det=[np.stack([x[k] for x in z]) for k in ("truth","picks","detected")]
    check(truth.shape==(N,2,3,5,27) and picks.shape==(N,2,3,9),"size")
    draws=np.random.default_rng(367124).integers(N,size=(4096,N))
    summaries={};idx=np.arange(N)
    for j,load in enumerate(("free","payload")):
        for l,stop in enumerate(STOPS):
            y=truth[:,j,l]
            base=y[:,0];table={}
            for k,name in enumerate(NAMES):
                picked=picks[:,j,l,k]
                sel=y[idx,picked];diff=sel-base
                gain=-diff[:,0]
                table[name]=dict(mean=sel.mean(0).tolist(),gain=gain.mean(),
                    gain_ci=np.quantile(gain[draws].mean(1),[.025,.975]).tolist(),
                    changed=int((picked!=0).sum()),actions=np.bincount(picked,minlength=len(GAIN)).tolist(),
                    regret=(sel[:,0]-y[:,:,0].min(1)).mean(),cost_up=int((gain< -1e-7).sum()),
                    ratio_up=int((diff[:,1]>1.e-7).sum()),any_peak_up=int((diff[:,9:21]>1.e-7).any(1).sum()),
                    max_current_up=diff[:,9:15].max(),max_shaft_up=diff[:,15:21].max(),
                    excursion40=int((sel[:,3]>40).sum()),outside=int(sel[:,8].sum()))
            summaries[f"{load}_{stop}"]=dict(active=int(det[:,j,l].sum()),table=table)
    report("e24",results=summaries,parents=N,seed=SEED,scenarios=WORLDS,levels=GAIN,
       columns=["cost","ratio","rms_mm","max_mm","unload_rad_s","clipped","I_max_A","shaft_max_Nm","outside"]+
       [f"J{i+1}_{k}" for k in ("A","Nm","fraction") for i in range(6)])
if __name__=="__main__":
    verify()
    if "score" not in sys.argv:
        with ProcessPoolExecutor(int(os.getenv("AS_WORKERS",16))) as pool:
            for j,_ in enumerate(pool.map(trial,range(2 if "smoke" in sys.argv else N))):
                if (j+1)%8==0:print("parents",j+1,flush=True)
    if "smoke" not in sys.argv:score()
