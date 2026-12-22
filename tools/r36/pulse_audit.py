"""Find and replay any shaft-increase cases that passed the broad E19 filter. Simulation diagnostics only."""
from common import *
import torch as t
import duration_grid as grid, duration as d, latemove as fb, plantdata as pd, retest
import fresh, coupled as c, reliability as g

def locate():
    flags=[];maxima={}
    ver=grid.sig()
    for s in SEEDS:
        with np.load(grid.ROOT/f"results{s}.npz") as a:
            check(np.array_equal(a["sig"],ver),"score")
            for name in ("limited","grid_limited"):
                idx=grid.NAMES.index(name)
                x=np.stack([a[f"ms{k*10}"][:,:,idx] for k in grid.DUR])
                np.testing.assert_array_equal(x[...,3],np.broadcast_to(x[:1,...,3],x[...,3].shape))
                maxima.setdefault(name,[]).append([int(x[0,...,3].sum()),*x[...,7:9].max((0,1,2)).tolist()])
                if name=="grid_limited":
                    flags.extend([(s,int(i),int(sign),1+int(k)) for k,i,sign in np.argwhere(x[...,6]>0)])
    return flags,maxima

def candidate(z,plan,force):
    out=fb.m.outcome(z+force[:,None,:,:][:,:,:, [2,1,3]],plan[:,0])
    return t.stack((fb.m.price(out),out[...,1],out[...,2]),-1)[0]

@t.inference_mode()
def replay(seed,i,sign,length):
    c.setup(seed)
    j,idx=divmod(i,pd.BLOCK)
    with np.load(d.ROOT/f"{j:03d}.npz") as batch:
        data={k:t.tensor(batch[k][idx:idx+1],device="cuda",dtype=t.float64)
              for k in ("p","hist","clean","plan","base","J","obs_expected")}
    pd.SPLITS["load"]=(d.SEED,d.N)
    _,latent,_,_,_=pd.inputs("load",j)
    true_d=t.tensor(latent[idx:idx+1],device="cuda",dtype=t.float64)
    nets={k:fresh.load_net(k,seed,g.signature()) for k in ("ordinary","weighted","weighted_random")}
    estimate=retest.infer_all(data,"clean",nets)["release3"]
    actions=grid.choose(data,estimate)[0,sign]
    old,new=int(actions[0]),int(actions[-1])
    check(old!=new,"example must change")
    p,hist,plan,obs=[data[k] for k in ("p","hist","plan","obs_expected")]
    x,base,step=fb.paths(p,estimate,hist,plan)
    amp=fb.pick(x,base,step,plan,obs,"ongoing")[1][0,sign].item()
    measured=list(grid.grid(base,step,obs))[length-1][:,sign]
    pred=candidate(x,plan,measured)
    def response(st):
        ts=t.arange(1,81,device=st.device)
        return st[:,(ts-12).clamp_min(0)]-st[:,(ts-12-4*length).clamp_min(0)]
    trueamp=.19*(2*sign-1)
    unit=response(step)
    at30=t.allclose(unit*amp,measured)
    correct_amp=candidate(x,plan,unit*trueamp)
    actual,_,sr=fb.paths(p,true_d,hist,plan)
    correct_system=candidate(actual,plan,response(sr)*amp)
    whole=candidate(actual,plan,response(sr)*trueamp)
    with np.load(grid.ROOT/f"{j:03d}.npz") as a:
        ref=a["truth"][idx,sign,length-1]
    np.testing.assert_allclose(whole.cpu().numpy(),ref,atol=1e-8,rtol=1e-8)
    check((pred[new,1:]<=pred[old,1:]+1e-8).all().item(),"predicted risk condition")
    check(ref[new,2]>ref[old,2]+1e-8,"replay")
    gap=lambda v:(v[new]-v[old]).tolist()
    return dict(seed=seed,parent=i,sign=2*sign-1,ms=length*10,old=old,new=new,estimate=estimate[0].tolist(),
       true_d=true_d[0].tolist(),estimated_Nm=amp,actual_Nm=trueamp,matched_onset_30ms=at30,
       predicted=pred.tolist(),truth=ref.tolist(),diff_pred=gap(pred),diff_force_true=gap(correct_amp),
       diff_params_true=gap(correct_system),diff_both_true=gap(whole))

if __name__=="__main__":
    verify()
    flags,maxima=locate()
    report("e19audit",replays=[replay(*flag) for flag in flags],by_seed=maxima,seeds=SEEDS,
           columns=["changed_sign_cases","max_I_increase_A","max_shaft_increase_Nm"],
           delta=["price_mrad_equivalent","peak_A","shaft_Nm"])
