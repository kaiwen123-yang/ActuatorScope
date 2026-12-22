"""E22: free-space full vs diagonal predictive action selection on the coupled motor model."""
from common import *
import sixplant as a
import sys
from concurrent.futures import ProcessPoolExecutor

ROOT=a.ROOT/"choice"
ROOT.mkdir(exist_ok=True)
SEED=367102
N=256
T=260
GOALS=("hold","static","relief","counter","mid")
def signature():return np.array([sha(Path(p)) for p in (__file__,a.__file__,a.rig.__file__)])
def candidates(p,F,i):
    q=p.q0;M=p.model
    rng=np.random.default_rng([367110,i])
    v=rng.normal(size=(96,6));v*=.07/np.linalg.norm(v,axis=1,keepdims=True)
    goals=q+v
    bounds=M.jnt_range
    def limit(g):return np.clip(g,bounds[:,0]+.01,bounds[:,1]-.01)
    # Static minimax posture is chosen without trajectory outcomes.
    def score(g):
        mass,bias,_,jac,point=a.terms(M,p.data,g,np.zeros(6))
        if np.linalg.norm(point-p.tip0)>.025:return np.inf
        return np.max(abs(bias-jac.T@F)/a.CAP)
    pool=np.vstack([q,limit(goals)])
    best=pool[np.argmin(list(map(score,pool)))]
    move=F@p.jac0
    # All coordinates are free, with bounded displacement of each reference.
    change=.05*move/max(np.linalg.norm(move),1e-12)
    counter=np.clip(-move*(1/a.KP+1/a.K),-.09,.09)
    return np.stack([q,best,limit(q+change),limit(q+counter),limit(q+counter*.5)])

def commands(q,goals):
    h=np.clip((np.arange(T)-10.)/100.,0.,1.)
    return q+(goals-q)[:,None,:]*(h*h*(3-2*h))[None,:,None]

def load(F,stop):
    h=np.minimum(1.,np.maximum(0.,(np.arange(T)-25)/30.))
    h[stop:]=0.
    return h[:,None]*F

def evaluate(p,cmd,F,stop,sub):
    trace,pos,req,end=p.trajectory(cmd,load(F,stop),sub)
    q,w,i,tau=trace[:,2],trace[:,3],trace[:,4],trace[:,5]
    motion=np.linalg.norm(pos-p.tip0,axis=1)*1000
    rms=np.sqrt(np.mean(motion**2))
    max_i=np.abs(i).max(0)
    max_tau=np.abs(tau).max(0)
    tail=float(np.linalg.norm(w[stop:],axis=1).max())
    normalized=np.maximum(max_i/a.IMAX,max_tau/a.CAP)
    clipped=np.any(abs(req)>a.CAP,axis=1).mean()
    out_of_range=np.any((q<p.model.jnt_range[:,0])|(q>p.model.jnt_range[:,1]))
    value=normalized.max()+.015*rms+.025*tail+clipped
    return np.r_[value,normalized.max(),rms,motion.max(),tail,clipped,max_i.max(),max_tau.max(),out_of_range,
                 normalized.argmax(),max_i,max_tau]

def trial(i,check_resolution=False):
    dest=ROOT/f"{i:04d}.npz"
    sig=signature()
    if not check_resolution and dest.exists():
        check(np.array_equal(np.load(dest)["sig"],sig),"signature");return
    q,F,delta=a.sample(SEED,i)
    data=[]
    for mass in a.LOADS:
        oracle=a.Plant(mass,q,delta)
        coupled=a.Plant(mass,q,np.zeros_like(delta))
        approx=a.Plant(mass,q,np.zeros_like(delta),diagonal=True)
        goals=candidates(coupled,F,i)
        cmd=commands(q,goals)
        check(np.all(cmd[:,:10]==q),"prefix")
        views=[(coupled,195,2),(approx,195,2),(oracle,195,4),(oracle,95,4)]
        if check_resolution:views+=[(oracle,195,8)]
        rows=[]
        for model,stop,sub in views:
            cache={};cases=[]
            for trajectory in cmd:
                k=trajectory.tobytes()
                if k not in cache:cache[k]=evaluate(model,trajectory,F,stop,sub)
                cases.append(cache[k])
            rows.append(np.stack(cases))
        data.append(rows)
    arr=np.array(data)
    check(np.isfinite(arr).all() and arr.max()<1.e6,"stability")
    if check_resolution:return np.max(np.abs(arr[:,2,:,:9]-arr[:,4,:,:9]),(0,1))
    save(dest,sig=sig,values=arr)

def run():
    verify();a.robot(0.);a.robot(.3)
    if "smoke" in sys.argv:
        errors=np.stack([trial(i,True) for i in (0,1)])
        print("refine",errors,flush=True)
        return
    with ProcessPoolExecutor(int(os.getenv("AS_WORKERS",16))) as pool:
        for j,_ in enumerate(pool.map(trial,range(N))):
            if (j+1)%16==0:print("parents",j+1,flush=True)
    score()

def score():
    rows=[]
    sig=signature()
    for i in range(N):
        with np.load(ROOT/f"{i:04d}.npz") as f:
            check(np.array_equal(f["sig"],sig),"lineage")
            rows.append(f["values"])
    z=np.stack(rows)
    check(z.shape==(N,2,4,5,22),"shape")
    results={}
    for k,mass in enumerate(("free","payload")):
        full,diag=z[:,k,0],z[:,k,1]
        idx=np.arange(N)
        p=full[:,:,0].argmin(1);q=diag[:,:,0].argmin(1)
        for j,name in enumerate(("matched","early")):
            truth=z[:,k,j+2]
            best=truth[:,:,0].argmin(1)
            tab={}
            for method,pick in (("hold",idx*0),("static",idx*0+1),("full",p),("diagonal",q),("oracle",best)):
                selected=truth[idx,pick]
                regret=selected[:,0]-truth[idx,best,0]
                increase=selected[:,1]-truth[:,0,1]
                tab[method]=dict(means=selected.mean(0).tolist(),regret=regret.mean(),tail13=np.sort(regret)[-13:].mean(),
                          lower=int((increase < -1e-7).sum()),higher=int((increase>1e-7).sum()),
                          limit=int((selected[:,8]>0).sum()),excursion40=int((selected[:,3]>40).sum()),
                          active_joint=np.bincount(selected[:,9].astype(int),minlength=6).tolist(),
                          actions=np.bincount(pick,minlength=5).tolist())
            dif=truth[idx,q,0]-truth[idx,p,0]
            rng=np.random.default_rng(367125)
            sample=rng.integers(N,size=(4096,N))
            results[mass+"_"+name]=dict(table=tab,changed=int((p!=q).sum()),gain=dif.mean(),
              interval=np.quantile(dif[sample].mean(1),[.025,.975]).tolist(),
              model_MAE={label:np.abs(h[:,:,:9]-truth[:,:,:9]).mean((0,1)).tolist() for label,h in (("full",full),("diagonal",diag))})
    report("e22",parents=N,seed=SEED,choices=GOALS,results=results,
        columns=["cost","max_fraction","tip_rms_mm","excursion_mm","release_rad_s","clipped_fraction",
                 "peak_A","peak_Nm","position_outside","argmax_index"]+[f"I{j}_A" for j in range(1,7)]+[f"shaft{j}_Nm" for j in range(1,7)])
if __name__=="__main__":
    if "score" in sys.argv:score()
    else:run()
