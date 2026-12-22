"""Held-out 90% simultaneous rectangle per arm. Two halves, split at robot level."""
from common import *
import validate26 as v, sense26 as s, jointnet as n
def joint_radius(errors):
    # inputs are calibration residuals only. Fit widths then calibrate simultaneous miss.
    check(errors.shape[1:]==(1024,12),"full calibration")
    unit=np.quantile(errors[:,:512],.75,axis=1).clip(min=1e-8)
    scores=np.max(errors[:,512:]/unit[:,None],axis=-1)
    idx=int(np.ceil(.90*513))-1
    return unit*np.sort(scores,axis=1)[:,idx,None]
def run():
    verify()
    code=v.artifact()
    truth={k:s.data(k)["truth"] for k in ("cal","dev")}
    rows={};radii={}
    for view in ("clean","burst","stale"):
        pred={}
        for split in truth:
            values=v.readpred(split,view)
            files=[np.load(v.ROOT/f"gn_{split}_{i}.npz") for i in range(32)]
            check(all(np.array_equal(f["sig"],code) for f in files),"gn")
            values["gn3"]=np.concatenate([f["gn3_"+view] for f in files])
            pred[split]=values
        table={}
        for name in v.METHODS:
            keys=[f"{name}_{s}" for s in SEEDS] if name in n.MODES else [name]
            e={k:np.abs(np.stack([pred[k][key] for key in keys])-truth[k][None]) for k in truth}
            radius=joint_radius(e["cal"])
            radii[view+"_"+name]=radius
            hit=e["dev"]<=radius[:,None]
            table[name]=dict(joint=hit.all(2).mean(),per_seed=hit.all(2).mean(1).tolist(),
                per_axis=hit.mean((0,1)).tolist(),radius=radius.mean(0).tolist(),
                interval_mean=radius.reshape(-1,2,6).mean((0,2)).tolist(),
                over_training_box=(radius>s.D).mean())
        rows[view]=table
    save(v.ROOT/"joint.npz",**radii,sig=code)
    report("e26u",results=rows,calibration=[512,512],nominal=.90,dev=1024)
if __name__=="__main__":run()
