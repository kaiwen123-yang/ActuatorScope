"""E23. Single six-axis recourse from a shared half-compensation prefix. Synthetic free-space wrench."""
from common import *
import sixplant as a, armchoice as b
from concurrent.futures import ProcessPoolExecutor
import sys
ROOT=a.ROOT/"feedback"
ROOT.mkdir(exist_ok=True)
SEED=367103
N=256
CUT=110
STOPS=(95,195)
NAMES=("return","half","continue","hold","full")

def version():return np.array([sha(Path(__file__)),*b.signature()])

def plans(p,F):
    q=p.q0
    offset=np.clip(-(F@p.jac0)*(1/a.KP+1/a.K),-.09,.09)
    limits=p.model.jnt_range
    offset=np.clip(q+offset,limits[:,0]+.01,limits[:,1]-.01)-q
    first=b.commands(q,np.stack([q+.5*offset,q,q+offset]))
    h=np.clip((np.arange(b.T)-CUT)/70.,0.,1.)
    v=.5*offset[None]*((3-2*h)*h*h)[:,None]
    ret=np.stack([first[0]-v,first[0],first[0]+v,first[1],first[2]])
    check((ret[:3,:CUT+1]==first[0,:CUT+1]).all(),"shared prefix")
    return ret

def rollout(p,cmd,F,stop,sub):
    tr,pos,req,last=p.trajectory(cmd,b.load(F,stop),sub)
    q,w,I,tau=tr[:,2],tr[:,3],tr[:,4],tr[:,5]
    travel=np.linalg.norm(pos-p.tip0,axis=1)*1e3
    rms=(travel@travel/len(travel))**.5
    peak=max((np.abs(I)/a.IMAX).max(),(np.abs(tau)/a.CAP).max())
    tail=np.linalg.norm(w[stop:],axis=1).max()
    clip=np.mean((abs(req)>a.CAP).any(1))
    outside=np.any((q<p.model.jnt_range[:,0])|(q>p.model.jnt_range[:,1]))
    cost=peak+.015*rms+.025*tail+clip
    # Drive-side angle and current only. All known by CUT. Subtract their pre-release baseline.
    observed=tr[[90,100,105,CUT]][:,[0,4]]
    quantum=np.array([.0005,.01])[:,None]
    measured=np.rint(observed/quantum)*quantum
    feature=(measured[1:]-measured[:1])/np.array([.001,.05])[:,None]
    return np.array([cost,peak,rms,travel.max(),tail,clip,abs(I).max(),abs(tau).max(),outside]),feature

def decide(signals,templates,costs):
    # For every supplied measured prefix independently. No true labels, post-cut measurements or actual outcome.
    delta=signals[:,None]-templates[None]
    dist=np.log1p(delta**2).sum((2,3,4))
    detect=dist.argmin(1)
    select=costs[:,:3,0].argmin(1)[detect]
    return detect,select,dist

def block(i):
    f=ROOT/f"{i:04d}.npz"
    sig=version()
    if f.exists():
        check(np.array_equal(np.load(f)["sig"],sig),"code");return
    q,F,x=a.sample(SEED,i)
    metrics=[];choices=[];distances=[];classes=[]
    for mass in a.LOADS:
        ref=a.Plant(mass,q,x)
        full=a.Plant(mass,q,np.zeros_like(x))
        diag=a.Plant(mass,q,np.zeros_like(x),True)
        cmd=plans(full,F)
        scores=[];seen=[]
        for model,sub in ((full,2),(diag,2),(ref,4)):
            pair=[];obs=[]
            for stop in STOPS:
                values=[];prefix=[]
                for k in range(5):
                    z,view=rollout(model,cmd[k],F,stop,sub)
                    values.append(z)
                    if k<3:prefix.append(view)
                np.testing.assert_array_equal(prefix[0],prefix[1])
                np.testing.assert_array_equal(prefix[0],prefix[2])
                obs.append(prefix[0]);pair.append(values)
            scores.append(np.array(pair));seen.append(np.stack(obs))
        full_id,selected,metric=decide(seen[2],seen[0],scores[0])
        diag_id,rough,_=decide(seen[2],seen[1],scores[1])
        frozen=scores[0][:,:3,0].mean(0).argmin()
        robust=scores[0][:,:3,0].max(0).argmin()
        picks=np.column_stack([np.tile(np.arange(5),(2,1)),np.full(2,frozen),np.full(2,robust),selected,rough,
                            scores[2][:,:3,0].argmin(1)])
        metrics.append(scores[2]);choices.append(picks);distances.append(metric)
        classes.append(np.stack([full_id,diag_id]))
    save(f,sig=sig,metrics=np.array(metrics),picks=np.array(choices),distance=np.array(distances),classify=np.array(classes))
def score():
    files=[np.load(ROOT/f"{i:04d}.npz") for i in range(N)]
    check(all(np.array_equal(f["sig"],version()) for f in files),"receipt")
    vals,picks,labels=[np.stack([f[k] for f in files]) for k in ("metrics","picks","classify")]
    check(vals.shape==(N,2,2,5,9) and np.isfinite(vals).all(),"matrix")
    names=(*NAMES,"mean","minimax","feedback","diag_feedback","best_continuation")
    results={}
    ix=np.arange(N)
    draws=np.random.default_rng(3671103).integers(N,size=(4096,N))
    for j,mass in enumerate(("free","payload")):
        for k,release in enumerate(("early","matched")):
            table={};rows={};pairs={}
            for z,name in enumerate(names):
                h=picks[:,j,k,z];row=vals[ix,j,k,h];rows[name]=row
                table[name]=dict(means=row.mean(0).tolist(),excursion40=int((row[:,3]>40).sum()),
                      actions=np.bincount(h,minlength=5).tolist(),tail13=np.sort(row[:,0])[-13:].mean(),
                      peak_up_vs_hold=int((row[:,1]>vals[:,j,k,3,1]+1e-7).sum()))
            for name in ("half","full","hold","mean","minimax","diag_feedback","best_continuation"):
                v=rows[name]-rows["feedback"]
                pairs[name]=dict(gain=v.mean(0).tolist(),ci_cost=np.quantile(v[draws,0].mean(1),[.025,.975]).tolist(),
                     wins=int((v[:,0]>1e-7).sum()),losses=int((v[:,0]<-1e-7).sum()))
            results[mass+"_"+release]=dict(correct=(labels[:,j,:,k]==k).sum(0).tolist(),table=table,pairs=pairs)
    report("e23",seed=SEED,parents=N,results=results,columns=["cost","load_ratio","rms_mm","max_mm","tail_rad_s","clip","I_A","shaft_Nm","outside"],labels=NAMES)

if __name__=="__main__":
    verify();a.robot(0.);a.robot(.30)
    if "score" not in sys.argv:
        with ProcessPoolExecutor(int(os.getenv("AS_WORKERS",16))) as pool:
            for j,_ in enumerate(pool.map(block,range(2 if "smoke" in sys.argv else N))):
                if (j+1)%16==0:print("six",j+1,flush=True)
    if "smoke" not in sys.argv:score()
