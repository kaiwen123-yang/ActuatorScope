"""Post-hoc observability and independent replay check for the P16 opening."""
import json
from pathlib import Path
from unittest.mock import patch
import numpy as np
from p16_shadow import SEED, data, engine, rt, samples, disturbance, SelectedPlant, OUT, hash_file


def visible(trace,unit,src,noise):
    # [world,action,time,channel]. Missing packets must not add evidence.
    idx=np.arange(3,trace.shape[2])
    idx=idx[(idx==3)|(src[idx]!=src[idx-1])]
    sample=src[idx]
    quant=np.rint(trace[:,:,sample,:2]/(unit*np.array([1.,100.]))+noise[sample])
    different=np.any(quant!=quant[:,:1],axis=(1,3))
    first=np.where(different,idx,trace.shape[2]).min(1)
    return first<17,first


def replay_one(e,d,pre,i,s,n):
    rx,plan,gain,ref=[d[k][i] for k in ("rx","plan","gain","ref")]
    costs=[]
    with rt.Observer(e,rx[:200],plan,gain,ref,pre[i],cut=200,signed=False,events=False) as m:
        m.prepare(0,0)
        m.update(rx[200:])
        for a in range(7):
            obj=SelectedPlant(d,i)
            obj.source=s[i]
            obj.stale=np.diff(obj.source,prepend=-1)==0
            obj.stale[:3],obj.stale[3]=True,False
            obj.noise=n[i]
            packet,first=obj.step(a)
            path=[first]
            with m.fork() as b:
                for step in range(1,12):
                    b.prepare(step*17,a)
                    b.update(packet)
                    a,tail=divmod(int(b.indices[1]),7)
                    packet,y=obj.step(a)
                    path.append(y)
                    if step==1:
                        # One unbroken 166-sample continuation, instead of replaying
                        # the tail index ten times in separate 17 ms calls.
                        z,_,_=data.fam.simulate(obj.x,obj.p,plan[tail,None,None,34:],
                                                np.array([[gain[tail]]]))
                        fixed=np.concatenate([first,y,z[0,0]])
            closed=np.concatenate(path)
            costs.append([1000*np.sqrt(((x-ref)**2).mean()) for x in (fixed,closed)])
    return np.array(costs).T


def main():
    e=engine()
    data.fam._LIB=e.lib.rollout
    with patch.dict(data.SPLITS,{"p16":(SEED,128)}):
        d,pre=data.raw("p16",0,32)
    src,noise=disturbance(d,SEED)
    frozen=OUT/"p16_shadow.npz"
    with np.load(frozen,allow_pickle=False) as f:
        once,q=f["once"],f["q"]
    ok=[]
    first=[]
    timing=[]
    for i,pid in enumerate(d["parent"]):
        rx,plan,gain,ref=[d[k][i] for k in ("rx","plan","gain","ref")]
        with rt.Observer(e,rx[:200],plan,gain,ref,pre[i],cut=200,signed=False,events=False) as m:
            m.prepare(0,0)
            m.update(rx[200:])
            f=m.features()
        # Only post-hoc evaluation sees the true state and future disturbance.
        xp=np.concatenate([d["cut"][i:i+1],f["state"]])
        pp=np.concatenate([d["params"][i:i+1],f["params"]])
        _,cut,tr=data.fam.simulate(xp,pp,np.tile(plan[None,:,:17],(5,1,1)),np.tile(gain[None],(5,1)),True)
        # Controlled delay diagnostic only. All paths share tail zero from t=17.
        _,_,tail=data.fam.simulate(cut.reshape(-1,19),pp.repeat(7,0),
                                   np.tile(plan[0,None,None,17:],(35,1,1)),
                                   np.full((35,1),gain[0]),True)
        tr=np.concatenate([tr,tail.reshape(5,7,183,9)],axis=2)
        def earliest(channel):
            return np.where((channel!=channel[:1]).any(0),np.arange(200),200).min()
        distinct=len(set((gain[a],*plan[a,:17]) for a in range(7)))
        timing.append([distinct,earliest(tr[0,:,:,7]),earliest(tr[0,:,:,0]),earliest(tr[0,:,:,1])])
        s,z=samples(pid,i%8//2)
        tests=[visible(tr[:1],rx[-1,6],src[i],noise[i])]
        tests.extend(visible(tr[1:],rx[-1,6],s[r],z[r]) for r in range(2))
        ok.append(np.concatenate([t[0] for t in tests]))
        first.append(np.concatenate([t[1] for t in tests]))
    # Audit the largest C5 proxy discrepancy, largest C3 loss vs GN4 and
    # largest C3 improvement vs C2. No case is used to tune the model.
    ids=np.array([224,225,229])
    costs=np.array([replay_one(e,d,pre,i,src,noise) for i in ids])
    np.testing.assert_allclose(costs[:,0],once[ids],rtol=0,atol=1e-9)
    np.testing.assert_allclose(costs[:,1],q[ids],rtol=0,atol=1e-9)
    dest=OUT/"p16_visible.npz"
    np.savez_compressed(dest,visible=np.stack(ok),first=np.stack(first),timing=np.array(timing),ids=ids,cost=costs)
    meta=dict(source=hash_file(frozen),sha=hash_file(dest),code=hash_file(Path(__file__)),
              root=SEED,parents=32,replay=True)
    dest.with_suffix(".json").write_text(json.dumps(meta,indent=2)+"\n",encoding="utf8")
    print("PASS",len(ok),"opening histories and",costs.size,"oracle costs")


if __name__=="__main__":
    main()
