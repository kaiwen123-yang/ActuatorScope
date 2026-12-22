"""E20D: exact-in-amplitude peak-increase check at fixed model and time grid. No claim between model samples."""
from common import *
import onset as o, onset_data as od, onset_score as oscore, uncertain_score as uscore
import torch as t
import latemove as fb, coupled as c, mechanics as m
import sys

ROOT=od.ROOT/"continuous"
ROOT.mkdir(exist_ok=True,parents=True)
EPS=1.e-8
def sig():return np.array([sha(Path(__file__)),sha(Path(oscore.__file__)),*o.version()])

def possible(base,candidate,response,low,high,eps=EPS):
    """For each row, can candidate peak minus base peak exceed eps anywhere on [low,high]?"""
    def pm(x):return t.cat([x,-x],1)
    B,C,H=map(pm,(base,candidate,response))
    # A line below the same-slope baseline line cannot win. A second necessary condition
    # compares its maximum to a lower bound for the minimum of the baseline envelope.
    left,right=H*low[:,None],H*high[:,None]
    floor=(B+t.minimum(left,right)).amax(1)
    rows,lines=t.where((C>B+eps)&(C+t.maximum(left,right)>floor[:,None]+eps))
    flags=t.zeros(len(base),device=B.device,dtype=t.int32)
    for ix,ln in zip(rows.split(32768),lines.split(32768)):
        intercept=C[ix,ln,None]-B[ix]-eps
        slope=H[ix,ln,None]-H[ix]
        where=-intercept/t.where(slope==0,t.ones_like(slope),slope)
        lo=t.maximum(low[ix],where.masked_fill(slope<=0,-t.inf).amax(1))
        hi=t.minimum(high[ix],where.masked_fill(slope>=0,t.inf).amin(1))
        # Direct inequality at a witness handles coinciding slopes and singleton intervals.
        witness=.5*(lo+hi)
        ok=(hi>=lo)&(intercept+slope*witness[:,None]).amin(1).gt(0)
        flags.scatter_add_(0,ix,ok.int())
    return flags>0

def inspect(z,unit,old,pick,low,high):
    idx=t.arange(len(old),device=z.device)
    before=z[idx,:,old]
    after=z[idx,:,pick]
    flags=[]
    for p in (1,2):
        x=before[:,:,None,:,p].expand(-1,-1,12,-1).flatten(0,2)
        y=after[:,:,None,:,p].expand(-1,-1,12,-1).flatten(0,2)
        dh=unit[:,:,:,p].flatten(0,1)
        w=possible(x,y,dh,low.repeat_interleave(60),high.repeat_interleave(60))
        flags.append(w.view(len(idx),-1).any(1))
    return t.stack(flags,1)

def proposal(worst,old):
    score=t.where((worst[:,:,1:]<=0).all(2),-worst[:,:,0],-t.inf)
    val,k=score.max(1)
    return t.where(val>1.e-10,k,old)

def batch(p,hist,plan,a):
    n=len(p);ix=t.arange(n,device=p.device)
    delta=a["center"][:,1:]
    d=(delta[:,None,:]+a["radius"][:,None,1:]*p.new_tensor([[0,0],[-1,-1],[-1,1],[1,-1],[1,1]])).clamp(
         -p.new_tensor([.45,.8]),p.new_tensor([.45,.8]))
    z,_,step=fb.paths(p.repeat_interleave(5,0),d.flatten(0,1),hist.repeat_interleave(5,0),plan.repeat_interleave(5,0))
    z=z.view(n,5,17,80,3);step=step.view(n,5,81,4)
    ref=plan[:,8]
    wide=m.price(m.outcome(z[:,0],ref)).argmin(1)
    coarse=a["old"]
    worst=t.full_like(a["strips"],-t.inf)
    pieces=[]
    for j in range(4):
        keep=a["valid"][:,j]
        h=int(keep.sum())
        if not h:continue
        unit=o.force_paths(step[keep].flatten(0,1),t.full((h*5,),j,device=p.device,dtype=t.long))
        L,H=a["low"][keep,j],a["high"][keep,j]
        change=o.worst(z[keep],unit,t.stack([L,(L+H)*.5,H],1),ref[keep],wide[keep])
        worst[keep]=t.maximum(worst[keep],change)
        pieces.append((keep,unit.view(h,5,12,80,3),L,H))
    worst[~a["valid"].any(1)]=0
    out={}
    for tag,old,delta in (("coarse",coarse,a["strips"]),("wide",wide,worst)):
        pick=proposal(delta,old)
        violated=t.zeros((n,2),dtype=t.bool,device=p.device)
        for mask,response,L,H in pieces:
            active=(old!=pick)[mask]
            if not active.any():continue
            selected=ix[mask][active]
            violated[selected]|=inspect(z[selected],response[active].flatten(0,1),old[selected],pick[selected],L[active],H[active])
        out[tag]=t.stack([old,pick,t.where(violated.any(1),old,pick),violated[:,0].long(),violated[:,1].long()],1)
    return out

@t.inference_mode()
def run(s):
    c.setup(s);code=sig()
    for tag in od.SETS:
        dst=ROOT/f"{tag}_{s}.npz"
        if dst.exists():
            check(np.array_equal(np.load(dst)["sig"],code),"stale run");continue
        data=od.load(tag)
        src=np.load(o.ROOT/f"{tag}_{s}.npz")
        check(np.array_equal(src["sig"],code[2:]),"upstream")
        arrays={k:src[k] for k in ("center","radius","valid","low","high","strips","old")}
        rows={}
        for i in range(0,od.N,128):
            gpu=lambda a:t.as_tensor(a[i:i+128],device="cuda")
            result=batch(*(gpu(data[k]) for k in ("p","hist","plan")),{k:gpu(v) for k,v in arrays.items()})
            for k,x in result.items():rows.setdefault(k,[]).append(x.cpu().numpy())
        choices={k:np.concatenate(v) for k,v in rows.items()}
        np.testing.assert_array_equal(choices["coarse"][:,1],oscore.policy(src["strips"],src["old"],0))
        check((choices["coarse"][:,0]==src["old"]).all(),"reference")
        save(dst,**choices,sig=code)
        print(tag,s,[(k,(v[:,0]!=v[:,2]).sum(),(v[:,1]!=v[:,2]).sum()) for k,v in choices.items()],flush=True)

def score():
    code=sig();results={}
    for tag in od.SETS:
        truth=od.load(tag)["truth"]
        runs=[np.load(ROOT/f"{tag}_{s}.npz") for s in SEEDS]
        check(all(np.array_equal(a["sig"],code) for a in runs),"receipts")
        groups={}
        for ref in ("coarse","wide"):
            options=np.stack([r[ref] for r in runs])
            base=options[:,:,0]
            def assess(idx):
                picks=options[:,:,idx]
                vals=np.stack([uscore.metrics(truth,p,b) for p,b in zip(picks,base)])
                tab=uscore.summary(vals,picks,base)
                tab.update(any_cost=int(vals[:,:,3].any(0).sum()),any_I=int(vals[:,:,4].any(0).sum()),
                           any_shaft=int(vals[:,:,5].any(0).sum()),large_rate=float((abs(picks-base)>=2).mean()))
                return tab
            tab={name:assess(j) for j,name in enumerate(("original","sampled","continuous"))}
            tab["veto_events"]=int((options[:,:,1]!=options[:,:,2]).sum())
            tab["veto_parents"]=int((options[:,:,1]!=options[:,:,2]).any(0).sum())
            groups[ref]=tab
        if tag=="clean":
            groups["case3945"]=np.stack([r["coarse"][3945] for r in runs]).tolist()
        results[tag]=groups
    report("e20d",results=results,columns=uscore.LABELS,parents=od.N,seeds=SEEDS,tolerance=EPS)
if __name__=="__main__":
    verify()
    if sys.argv[1]=="score":score()
    else:run(int(sys.argv[1]))
