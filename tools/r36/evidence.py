"""Reproduce existing R36 signed reads, source contrasts and upper support diagnostics."""
from common import *
from concurrent.futures import ProcessPoolExecutor
from itertools import product
import torch as th
import pilot, longrun as lr

def readout(tag):
    with np.load(DATA/(tag+".npz")) as a:
        x=th.from_numpy(a["x"]);y=th.from_numpy(a["y"])
    read,posterior=pilot.odds(x)
    # perturb the entire measured current history and its differences; weights must stay identical
    altered=x.clone();altered[...,3:5].neg_()
    check(th.equal(read,pilot.odds(altered)[0]),"signed shortcut")
    d=read.abs().sum(2)
    off=d<1.e-6
    dynamic=(x[...,0].abs().amax(2)>1.e-6)|(x[...,2].abs().amax(2)>1.e-6)
    variation=x[...,3].amax(2)-x[...,3].amin(2)
    peak=(x[:,:,-1,3]+y[...,1]).abs().argmax(1)
    active_near_peak=off[th.arange(len(x)),peak]
    return tag,dict(axes=x.shape[1],axis_windows=off.numel(),windows=len(x),
      silent=int(off.sum()),exact_zero=int((d==0).sum()),silent_peak=int(active_near_peak.sum()),
      active_motion=int(dynamic.sum()),silent_and_moving=int((off&dynamic).sum()),
      silent_and_current_changes=int((off&(variation>1e-6)).sum()),silent_by_axis=off.sum(0).tolist(),
      l1=stats(d.numpy()),avg_l1=float(d.mean()),current_blind_gate=True,
      top_axis_hist=th.bincount(peak,minlength=x.shape[1]).tolist(),
      cancellation=float((1-read.sum(2).abs()/(d+1e-10))[~off].mean()))

def coverage(split):
    """The price vector for any convex weight vector lies inside the per-action range."""
    p=th.load(DATA/"bank"/(split+".pt"),weights_only=True,map_location="cpu")
    x,w,ev,msg,v,y=p["pack"]
    lo=v.amin(1);hi=v.amax(1)
    floor=th.maximum(lo-y,y-hi).clamp_min(0)
    act=v[:,:,1:]-v[:,:,:1]
    diff=y[:,1:]-y[:,:1]
    de=th.maximum(act.amin(1)-diff,diff-act.amax(1)).clamp_min(0)
    return split,dict(parents=len(y),outside_fraction=(floor>1.e-6).float().mean((0,1)).tolist(),
         absolute_mae_floor=floor.mean((0,1)).tolist(),effect_mae_floor=de.mean((0,1)).tolist(),
         all_actions_shaft_out=int(((y[:,:,2]-hi[:,:,2])>.1).all(1).sum()),
         zero_message=float((msg.abs().sum((1,2))<1.e-6).float().mean()),
         l1_by_head=msg.abs().sum(1).mean(0).tolist(),
         prior_ess=stats((1/w.square().sum(1)).numpy()))

def CI(v):
    a=v.mean(0)
    boot=np.random.default_rng(362812).integers(0,12,(10000,12))
    lo,hi=np.quantile(a[boot].mean(1),[.025,.975],axis=0)
    return dict(gain=a.mean(0).tolist(),lo=lo.tolist(),hi=hi.tolist(),wins=(a>0).sum(0).tolist(),
      by_seed=v.mean(1).tolist(),leave_min=((a.sum(0)-a)/11).min(0).tolist(),leave_max=((a.sum(0)-a)/11).max(0).tolist())

def panel(n):
    v={};ts={}
    for model in ["plain","signed"]:
        for arm in ("T5","T6","Ktime","T5-X"):
            arr=[]
            for s in SEEDS:
                p=lr.name(model,s,arm,n)
                check(sha(p)==json.loads((lr.DEST/f"manifest_{n}.json").read_text())[p.stem],"H receipt")
                st=th.load(p,map_location="cpu",weights_only=True)
                check(st["sig"]["code"]==lr.signature(),"H signature")
                arr.append(st["values"])
            v[model,arm]=np.array(arr)[:,-1]*[1.,1000.,1000.,1000.]
    for m in ("signed","plain"):
        for b in ("T5","Ktime","T5-X"):
            ts[m+"_gain_over_"+b]=CI(v[m,b]-v[m,"T6"])
    for b in ("T5","T6","Ktime","T5-X"):
        ts["signed_vs_plain_"+b]=CI(v['plain',b]-v["signed",b])
    ts["aligned_interaction"]=CI((v["signed","Ktime"]-v["signed","T6"])-(v["plain","Ktime"]-v["plain","T6"]))
    return str(12*n),ts

if __name__=="__main__":
    verify();th.set_num_threads(1)
    with ProcessPoolExecutor(8) as pool:
        a=dict(pool.map(readout,["H_train","H_validation","K","P","PX","S"]))
        b=dict(pool.map(coverage,["dev","shift","repeat","repeat_shift","extra_shift"]))
        c=dict(pool.map(panel,(1,2,4,8)))
    report("d1",reads=a,support=b,comparison=c,columns=["q_mrad","i_mA","peak_mA","under_mA"])
