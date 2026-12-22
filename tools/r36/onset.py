"""E20C. Intersect quantization strips for unknown onset, amplitude and uncertain nominal parameters."""
from common import *
import torch as t
import onset_data as od, uncertain_fit as uf, uncertain_data as ud, latemove as fb, coupled as c
import mechanics as m, fresh, reliability, duration_grid as legacy
import sys
ROOT=od.ROOT/"scores"
ROOT.mkdir(exist_ok=True)
MODES=("duration","joint","scaled","strips","blind")
def version():
    return np.array([sha(Path(__file__)),*od.sig(),*uf.signature()])

def strips(base,step,feed,coarse):
    # [parent,5 models,4 samples,2 ports]; start is an unknown discrete nuisance parameter.
    t0=t.arange(4,device=step.device)
    sample=(t0+1)*4
    ix=(sample[None]-4*t0[:,None]).clamp_min(0)
    H=step[:,:,ix,:2]
    y=feed[:,None]-base[:,0,None,:4]
    # At most +/- .35 Nm. Envelope computed without the actual system offset.
    q=feed.new_tensor([.0005,.01])*(2 if coarse else 1)
    tol=q*.5+(base[:,:,0:4]-base[:,0:1,0:4]).abs().amax(1)[:,None]+.35*(H-H[:,0:1]).abs().amax(1)+1.e-8
    J=H[:,0]
    detectable=J.abs()>1.e-10
    denom=t.where(detectable,J,t.ones_like(J))
    a,b=(y-tol)/denom,(y+tol)/denom
    lo=t.where(detectable,t.minimum(a,b),-.35).amax((2,3)).clamp_min(-.35)
    hi=t.where(detectable,t.maximum(a,b),.35).amin((2,3)).clamp_max(.35)
    mask=(lo<=hi)&(detectable|(y.abs()<=tol)).all((2,3))
    return lo,hi,mask

def force_paths(step,start):
    # All plans share the observed 40 ms. Vary remaining duration by 0..110 ms.
    n=step.shape[0]
    ts=t.arange(1,81,device=step.device)
    expiry=t.arange(4,16,device=step.device)
    onset=step[t.arange(n,device=step.device)[:,None],(ts[None]-4*start[:,None]).clamp_min(0)]
    fall=step[:,(ts[None]-4*expiry[:,None]).clamp_min(0)]
    return (onset[:,None]-fall)[...,[2,1,3]]

def worst(z,unit,amps,ref,old):
    """Worst of each signed candidate increment, over permitted plant copies, times and amplitudes."""
    n,h=z.shape[:2]
    v=unit.reshape(n,h,12,80,3)
    out=None
    for col in amps.unbind(1):
        cur=z[:,:,None]+col[:,None,None,None,None,None]*v[:,:,:,None]
        peak=cur[...,1:].abs().amax(-2)
        err=cur[...,0]-ref[:,None,None,None,:].repeat_interleave(4,4)
        price=1000*err.square().mean(-1).sqrt()+2*peak.sum(-1)
        vals=t.cat([price[...,None],peak],-1)
        delta=vals-vals.gather(3,old[:,None,None,None,None].expand(-1,h,12,1,3))
        result=delta.amax((1,2))
        out=result if out is None else t.maximum(out,result)
    return out

def decide(p,hist,plan,feed,est,coeff,coarse):
    # No true force, timing, outputs or hidden coefficients in this interface.
    center=est["center"];n=len(p)
    r=est["unit"]*coeff
    corner=p.new_tensor([[0,0],[-1,-1],[-1,1],[1,-1],[1,1]])
    bound=p.new_tensor([.45,.8])
    d=(center[:,None,1:]+r[:,None,1:]*corner).clamp(-bound,bound)
    z,b,step=fb.paths(p.repeat_interleave(5,0),d.flatten(0,1),hist.repeat_interleave(5,0),plan.repeat_interleave(5,0))
    z=z.view(n,5,17,80,3);b=b.view(n,5,20,2);step=step.view(n,5,81,4)
    ref=plan[:,8];base=m.outcome(z[:,0],ref)
    price=m.price(base)
    old=price[:,ud.SMALL].argmin(1)*8
    raw=t.cat([price[:,:,None],base[...,1:]],2)
    blind=raw-raw[t.arange(n,device=p.device),old][:,None,:]
    low,high,ok=strips(b,step,feed,coarse)
    amp=center[:,0:1]
    unit=force_paths(step.flatten(0,1),est["start"].repeat_interleave(5))
    time=worst(z[:,0:1],unit.view(n,5,12,80,3)[:,0],amp,ref,old)
    def uncertain(mult):
        radius=r[:,:1]*mult
        return worst(z,unit,t.cat([amp,amp-radius,amp+radius],1),ref,old)
    joint=uncertain(1)
    scaled=uncertain(2) if coarse else joint
    out=t.full_like(joint,-t.inf)
    for j in range(4):
        keep=ok[:,j]
        m0=int(keep.sum())
        if not m0:continue
        u=force_paths(step[keep].flatten(0,1),t.full((5*m0,),j,device=p.device,dtype=t.long))
        L,H=low[keep,j],high[keep,j]
        delta=worst(z[keep],u,t.stack([L,(L+H)*.5,H],1),ref[keep],old[keep])
        out[keep]=t.maximum(out[keep],delta)
    # Without a feasible template retain the common original. No extrapolation.
    out[~ok.any(1)]=0
    return dict(duration=time,joint=joint,scaled=scaled,strips=out,blind=blind,old=old,
                center=center,radius=r,low=low,high=high,valid=ok,start=est["start"])

@t.inference_mode()
def run(s):
    verify();c.setup(s);ver=version()
    nets={k:fresh.load_net(k,s,reliability.signature()) for k in ("ordinary","weighted","weighted_random")}
    coef=t.tensor(np.load(uf.ROOT/f"error_{s}.npz")["calibration"],device="cuda")
    for tag in ("case",*od.SETS):
        dest=ROOT/f"{tag}_{s}.npz"
        if dest.exists():
            check(np.array_equal(np.load(dest)["sig"],ver),"code");continue
        data=uf.legacy_point() if tag=="case" else od.load(tag)
        rows={}
        for i in range(0,len(data["p"]),128):
            batch={k:t.tensor(data[k][i:i+128],device="cuda") for k in uf.KEYS}
            est=uf.estimate(batch,nets)
            result=decide(batch["p"],batch["hist"],batch["plan"],batch["feed"],est,coef,tag in ("coarse","timing"))
            for k,z in result.items():rows.setdefault(k,[]).append(z.cpu().numpy())
        arr={k:np.concatenate(z) for k,z in rows.items()}
        for k in MODES:
            check(np.isfinite(arr[k]).all(),"finite")
            np.testing.assert_allclose(arr[k][np.arange(len(arr[k])),arr["old"]],0,atol=1.e-9)
        save(dest,sig=ver,**arr)
        print("done",s,tag,len(arr["old"]),t.cuda.max_memory_allocated()//2**20,flush=True)

if __name__=="__main__":run(int(sys.argv[1]))
