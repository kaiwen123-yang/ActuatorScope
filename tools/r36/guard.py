"""Post-hoc challenge of the geometric winner on new parents. Dynamics remain synthetic."""
from arm import *
from arm import execute, CAP, KP, KD, jac, model
SEED=361491
N_G=1024

def trial(k):
    rng=np.random.default_rng([SEED,k]);m=model(.30)
    q=rng.uniform([-.36,.21,-.85,-.4,-.52,-.3],[.36,.68,-.34,.4,-.12,.3])
    direction=rng.normal(size=3);F=direction/np.linalg.norm(direction)*rng.uniform(5.,16.)
    theta=(KP*rng.uniform(.8,1.2,6),KD*rng.uniform(.8,1.2,6),
           rng.uniform(.002,.008,6),rng.uniform(.012,.055,6))
    d=mj.MjData(m);d.qpos[:]=q;mj.mj_forward(m,d)
    start=arm.tcp(d).copy();J=np.zeros((3,6))
    r=rng.normal(size=(63,6));bank=np.vstack([q,q+.1*r/np.linalg.norm(r,axis=1,keepdims=True)])
    vals=[]
    for p in bank:
        d.qpos[:]=p;mj.mj_forward(m,d);jac(m,d,J)
        a=J.T@F
        vals.append([np.linalg.norm(arm.tcp(d)-start),max(abs(d.qfrc_bias-a)/CAP),a@a/(F@F)])
    dist,load,info=np.array(vals).T
    pick=lambda mask:np.where(mask,load,np.inf).argmin()
    static=pick(dist<=.040)
    aware=pick((dist<=.040)&(info>=info[0]))
    short=pick((dist<=.022)&(info>=info[0]))
    # Do not let the deployed predictor see true gains, damping, lag or friction.
    pred_theta=(KP,KD,np.full(6,.005),np.full(6,.03))
    candidates=sorted({0,int(aware),int(short),int(pick((dist<=.030)&(info>=info[0])))})
    pred={i:execute(m,q,bank[i],F,pred_theta) for i in candidates}
    nominal=pred[0]
    allowed=[i for i in candidates if pred[i][5]<=36 and pred[i][0]<=1 and
             pred[i][6]<=nominal[6]+.02 and pred[i][4]<=nominal[4]+6]
    guarded=min([0]+allowed,key=lambda i:(pred[i][0],i))
    best=min(candidates,key=lambda i:(pred[i][0],i))
    out=[];cache={}
    for i in (0,static,aware,short,best,guarded):
        if i not in cache:cache[i]=execute(m,q,bank[i],F,theta)
        out.append(np.r_[cache[i],float(i!=0),info[i]-info[0]])
    return np.array(out)

def batch(start):
    path=DATA/"guard"/f"{start}.npz"
    code=sha(Path(__file__))+sha(Path(__file__).with_name("arm.py"))
    if path.exists():
        with np.load(path) as z:
            check(z["key"].item()==code,"stale arm")
            return z["res"]
    data=np.stack([trial(i) for i in range(start,start+8)])
    save(path,res=data,key=np.array(code))
    return data

def evaluate_all():
    verify()
    (DATA/"guard").mkdir(exist_ok=True)
    with ProcessPoolExecutor(int(os.environ.get("AS_WORKERS",14))) as e:
        a=np.vstack(list(e.map(batch,range(0,N_G,8))))
    check(a.shape==(N_G,6,10) and np.isfinite(a).all(),"guard shape")
    stats={}
    for j,tag in enumerate(("hold","static","aware","short","predicted","guarded")):
        v=a[:,j];gap=v[:,0]-a[:,0,0]
        rng=np.random.default_rng(361492)
        ci=np.quantile(np.concatenate([gap[rng.integers(N_G,size=(200,N_G))].mean(1) for _ in range(50)]),[.025,.975])
        stats[tag]=dict(changed=int(v[:,8].sum()),max_demand=float(v[:,0].mean()),delta=float(gap.mean()),ci=ci.tolist(),
              exceeded_40mm=int((v[:,5]>40).sum()),clipped=int((v[:,3]>0).sum()),info_lower=int((v[:,9]<-1e-12).sum()),
              tracking_mrad=float(v[:,4].mean()),release_rad_s=float(v[:,6].mean()),higher=int((gap>1e-8).sum()),
              lower=int((gap< -1e-8).sum()))
    report("guard",parents=N_G,seed=SEED,results=stats)
if __name__=="__main__":evaluate_all()
