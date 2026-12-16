"""P12J. How much of a 24 ms delay benefit can one known command bit recover?"""
import numpy as np
from pathlib import Path
import json
from p11_family import simulate,start,P0,rms,digest
from p11_physics import select,refine,history,norm
from p12_gate import delay,table
from p12_identify import data,improve,OUT,sig
from p12_screen import fetch,ci
from p11_dag import now,record,locked

HERE = OUT/"command"


def action(h,plan,gain,goal,task):
    # h contains delayed receive and untouched sent records. At this delay the
    # measurements cannot yet have seen the 14 issued commands being ablated.
    signals = h.copy()
    signals[:,216:230,0] = 0.
    np.testing.assert_array_equal(signals[::2],signals[1::2])
    assert np.all(np.arange(h.shape[1])[None]-np.rint(1000*h[:,:,3])<216)
    prefix = signals[::2].copy()
    # Rebuild the known no-intervention reference from the exogenous plan.
    u = np.broadcast_to(h[:,0,0,None],(len(h),14)).copy()
    t4 = task==4
    u[t4] = goal[t4,175:189]
    pulse = h[:,216:230,0]-u
    assert (np.ptp(pulse,axis=1)<1e-12).all()
    direction = np.sign(pulse[:,:1])
    bank = select(prefix,"known",8).reshape(len(prefix),8,16)[:,:4].copy()
    bank[:,0] = refine(prefix,bank[:,0])
    p = improve(np.repeat(prefix,4,0),bank.reshape(-1,16))
    _,_,r = history(np.repeat(prefix,4,0),p)
    score = norm(r).reshape(len(prefix),4)
    weight = 1/(1+10*score)
    weight = np.repeat(weight/weight.sum(1,keepdims=True),2,0)
    p = p.reshape(len(prefix),4,16).repeat(2,0).reshape(-1,16)
    out = {}
    for name,correction in [("full",pulse),("direction",.1775*direction),
                            ("lost",0.),("reverse",-pulse)]:
        view = h.copy()
        if name!="full":
            view[:,216:230,0] = u+correction
        cut,_,res = history(np.repeat(view,4,0),p)
        np.testing.assert_array_equal(res.reshape(len(view),4,-1)[::2],r.reshape(len(prefix),4,-1))
        np.testing.assert_array_equal(res.reshape(len(view),4,-1)[1::2],r.reshape(len(prefix),4,-1))
        y = simulate(cut,p,plan.repeat(4,0),gain.repeat(4,0))[0].reshape(len(h),4,7,200)
        out[name] = (weight[:,:,None]*rms(y-goal[:,None,None])).sum(1).argmin(1)
        if name=="lost":
            np.testing.assert_array_equal(out[name][::2],out[name][1::2])
    np.testing.assert_array_equal(out["reverse"].reshape(-1,2)[:,::-1].ravel(),out["full"])
    nominal = np.tile(P0,(len(h),1))
    cut = simulate(start(h[:,:,0]),nominal,h[:,None,:,0])[1][:,0]
    y = simulate(cut,nominal,plan,gain)[0]
    out["command_only"] = rms(y-goal[:,None]).argmin(1)
    return out


def main():
    source = fetch("repeat","excited")
    sigs = dict(source=sig(),script=digest(Path(__file__)))
    parts = []
    for i in range(1024,1536,32):
        path = HERE/f"{i}.npz"
        done = path.with_suffix(".done")
        if done.exists():
            assert json.loads(done.read_text())==dict(config=sigs,sha=digest(path),exit=0)
        else:
            visible,_ = data(np.arange(i,i+32),True)
            choices = action(delay(visible["rx"],24),visible["plan"],visible["gain"],visible["ref"],
                             np.repeat(1+np.arange(i,i+32)%4,8))
            np.savez(path,**choices)
            record(done,dict(config=sigs,sha=digest(path),exit=0))
        with np.load(path) as f:
            parts.append({k:f[k] for k in f.files})
        record(HERE/"heartbeat.json",dict(last=i+32,updated=now()))
        print("done",i+32,flush=True)
    picks = {k:np.concatenate([d[k] for d in parts]) for k in parts[0]}
    np.testing.assert_array_equal(picks["full"],source["GN4_24"][:,0])
    rows,parents = [],[]
    for t in range(5):
        ix = source["parent"]%4==t-1 if t else np.ones(len(source["parent"]),bool)
        j = source["J"][ix]
        ids = source["parent"][ix][::8]
        n = len(ids)
        reg = {k:(j[np.arange(len(j)),a[ix]]-j.min(1)).reshape(n,8).mean(1) for k,a in picks.items()}
        draw = np.random.default_rng(111217).integers(n,size=(10000,n))
        for name,r in reg.items():
            delta = r-reg["full"]
            lo,hi = ci(delta[draw].mean(1))
            rows.append(dict(task=t,model=name,parents=n,histories=len(j),regret_mrad=r.mean(),
                       gap_vs_full=delta.mean(),lo=lo,hi=hi,changed=int((picks[name][ix]!=picks["full"][ix]).sum()),
                       distinct_AB=int((picks[name][ix][::2]!=picks[name][ix][1::2]).sum())))
        if not t:
            for i,pid in enumerate(ids):
                parents.append(dict(parent=pid,task=1+pid%4,**{k:v[i] for k,v in reg.items()}))
    table("command",rows)
    table("command_parents",parents)
    print(rows[:5])


if __name__=="__main__":
    with locked(HERE):
        main()
