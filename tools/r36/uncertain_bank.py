"""E20B. Dense response branches on parameters x amplitude x remaining time. No label arguments."""
from common import *
import uncertain_data as ud, uncertain_fit as uf, latemove as fb, mechanics as m, coupled as c
import torch as t
import sys

ROOT=ud.ROOT/"bank"
ROOT.mkdir(exist_ok=True)
OPTIONS=("blind","point","duration","amplitude","joint","scaled","legacy")
def signature():return np.array([sha(Path(__file__)),*uf.signature()])

def evaluate(z,step,amp,start,ref):
    n=len(z)
    # Durations share the exact same input through the observation time for a given start.
    ts=t.arange(1,81,device=z.device)
    dur=t.arange(1,13,device=z.device)
    k=ts[None,:]-4*start[:,None]
    past=step[t.arange(n,device=z.device)[:,None],k.clamp_min(0)]
    tail=step[t.arange(n,device=z.device)[:,None,None],(k[:,None]-4*dur[None,:,None]).clamp_min(0)]
    shift=(past[:,None]-tail)[...,[2,1,3]]
    # n, amplitude, duration, action, sample, output
    x=z[:,None,None]+amp[:,:,None,None,None,None]*shift[:,None,:,None]
    error=x[...,0]-ref[:,None,None,None,:].repeat_interleave(4,4)
    peaks=x[...,1:].abs().amax(-2)
    costs=(error.square().mean(-1)+1.e-16).sqrt()*1000+2*peaks.sum(-1)
    return t.cat([costs[...,None],peaks],-1)

def contrast(prices,old):
    x=prices.reshape(len(old),-1,17,3)
    delta=x-x.gather(2,old[:,None,None,None].expand(-1,x.size(1),1,3))
    return t.cat([delta.mean(1),delta.amax(1),delta.amin(1)],2)

def combine(cells):
    z=t.stack(cells,1)
    return t.cat([z[...,:3].mean(1),z[...,3:6].amax(1),z[...,6:9].amin(1)],2)

def bank(p,hist,plan,center,radius,start,legacy,legacy_start,resolution):
    amp=center[:,0];delta=center[:,1:]
    ref=plan[:,8]
    out={};joint=[];scaled=[]
    for j,(a,b) in enumerate(((0,0),(-1,-1),(-1,1),(1,-1),(1,1))):
        d=delta+radius[:,1:]*p.new_tensor([a,b])
        # Restrict to the same feasible box as the estimator.
        d=d.clamp(-p.new_tensor([.45,.8]),p.new_tensor([.45,.8]))
        z,_,step=fb.paths(p,d,hist,plan)
        if j==0:
            peak=z[...,1:].abs().amax(2)
            cost=m.price(m.outcome(z,ref))
            old=cost[:,ud.SMALL].argmin(1)*8
            out["blind"]=contrast(t.cat([cost[:,:,None],peak],2),old)
            orig=evaluate(z,step,legacy[:,None],legacy_start,ref)
            out["legacy"]=contrast(orig,old)
        hi=radius[:,0]
        pred=evaluate(z,step,t.stack([amp,amp-hi,amp+hi],1),start,ref)
        if not j:
            out["point"]=contrast(pred[:,0,7],old)
            out["duration"]=contrast(pred[:,0],old)
            out["amplitude"]=contrast(pred,old)
        joint.append(contrast(pred,old))
        if resolution!=1:
            more=evaluate(z,step,t.stack([amp-hi*resolution,amp+hi*resolution],1),start,ref)
            scaled.append(contrast(t.cat([pred[:,:1],more],1),old))
    out["joint"]=combine(joint)
    out["scaled"]=combine(scaled) if scaled else out["joint"]
    out["old"]=old
    return out

@t.inference_mode()
def predict(tag,s):
    sig=signature()
    dst=ROOT/f"{tag}_{s}.npz"
    if dst.exists():
        check(np.array_equal(np.load(dst)["sig"],sig),"stale bank");return
    a=uf.legacy_point() if tag=="case" else ud.load(tag)
    with np.load(uf.ROOT/f"{tag}_{s}.npz") as z:
        check(np.array_equal(z["sig"],sig[1:]),"fit")
        inputs=[a[k] for k in ("p","hist","plan")]+[z[k] for k in ("center","radius","start","legacy","legacy_start")]
    rows={}
    for i in range(0,len(inputs[0]),256):
        b=[t.as_tensor(x[i:i+256],device="cuda") for x in inputs]
        v=bank(*b,2 if tag=="shift" else 1)
        for k,y in v.items():rows.setdefault(k,[]).append(y.cpu().numpy())
    arr={k:np.concatenate(v) for k,v in rows.items()}
    for k in OPTIONS:
        z=arr[k]
        check(np.isfinite(z).all() and np.max(abs(z[np.arange(len(z)),arr["old"]]))<1e-9,"baseline identity")
        check((z[...,3:6]+1e-10>=z[...,:3]).all() and (z[...,:3]+1e-10>=z[...,6:9]).all(),"order")
    save(dst,sig=sig,**arr)
    print(tag,s,len(arr["old"]),"MiB",t.cuda.max_memory_allocated()//2**20,flush=True)

if __name__=="__main__":
    verify();s=int(sys.argv[1]);c.setup(s)
    for tag in ("case","threshold","eval","shift"):predict(tag,s)
