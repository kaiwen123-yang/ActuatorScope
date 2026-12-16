"""H1 development stress tests. No new independent parent, no fitting or calibration."""
import numpy as np
from p11_family import simulate, load, start, rms, WORK, digest
from p11_tasks import table


def panel(name, task, y, idx, mask, ref, tol, latent, equal_mechanics, law):
    j = rms(y-ref[:,None,None])
    effect = y[:,:,1:]-y[:,:,:1]
    sep = rms(effect[:,1]-effect[:,0]).mean(-1)
    both = j.mean(1).min(1)-j.min(2).mean(1)
    assert both.min()>-1.e-8
    good = j<=j.min(2,keepdims=True)+tol
    changed = ~(good[:,0]&good[:,1]).any(1)
    strict = j.argmin(2)[:,0]!=j.argmin(2)[:,1]
    def avg(v):
        return v[mask].mean() if mask.any() else "NA"
    return dict(experiment=name,task=task,law=law,parents=len(np.unique(idx)),pairs=len(idx),
                matched=int(mask.sum()),matched_parents=len(np.unique(idx[mask])),
                mechanically_equal=int((mask&equal_mechanics).sum()),
                nonzero_memory=int((mask&(abs(latent)>1e-9)).sum()),
                mean_abs_integral_gap_Nm=avg(abs(latent)),change_strict=int(strict[mask].sum()),
                change_tied=int(changed[mask].sum()),fraction=avg(changed),
                half_effect_separation_mrad=avg(.5*sep),mean_forced_regret_mrad=avg(both),
                population_contribution_mrad=(both*mask).mean(),tie_mrad=tol)


def main():
    d = load("train",True)
    ids = d["parent"][::2]
    rx = d["rx"].reshape(-1,2,240,8)
    y = d["labels"].reshape(-1,2,7,200)
    cmd = d["plan"][::2]
    gain = d["gain"][::2]
    ref = d["ref"][::2]
    menu = (cmd==d["plan"][1::2]).all((1,2))
    z = d["cut"][::2,5]-d["cut"][1::2,5]
    keep = np.arange(19)!=5
    eq = (d["cut"][::2,keep]==d["cut"][1::2,keep]).all(1)
    rows = []
    for k in range(4):
        ix = ids%4==k
        tol = np.quantile(abs(d["aa"][d["parent"]%4==k]),.95)
        for span in (10,25,50,100):
            # Sensor outage over last span; commands still sent. A short observer
            # is allowed the last received packet as well as 10 issued commands.
            a = rx[:,0,239-span]
            b = rx[:,1,239-span]
            early = (rx[:,0,:-span]!=rx[:,1,:-span]).any((1,2))
            short = (rx[:,0,-10:,0]==rx[:,1,-10:,0]).all(1)
            mask = menu & short & early & (a==b).all(1)
            # Last nonzero T4 correction uses the previous-cycle sample at
            # receive index 40+136. A longer outage invalidates that menu.
            if k==3 and 239-span<176:
                mask[:] = False
            rows.append(panel(f"outage_{span}",k+1,y[ix],ids[ix],mask[ix],ref[ix],tol,z[ix],eq[ix],"all"))
    # Retain the same mechanical object per original training parent. Drive it
    # into sustained clipping from rest. Vary early demand, then issue exactly
    # the same delayed commands. Only the *input* is intervened on.
    s = rx[:,0,0,0]
    n = len(ids)
    p = d["params"][::2].copy()
    p[:,10:13] = [1.,1e4,1e8]  # isolate integration memory from ramp state
    laws = np.select([p[:,8]==0,p[:,9]==0,p[:,9]==1,p[:,9]==2],
                     ["PD","backcalc","conditional","clamp"],default="free")
    sign = np.sign(ref[:,50]-s)
    u = np.broadcast_to(s[:,None,None],(n,2,240)).copy()
    u[:,:,-30:-16] -= sign[:,None,None]*np.array([.28,.44])[None,:,None]
    u[:,:,-16:] -= sign[:,None,None]*.44
    _,end,r = simulate(start(u[:,0]),p,u,trace=True)
    # Never equate states by hand. Test equality in the pre-cut sensors,
    # mechanics, queue, thermal and friction states; identify surviving pairs.
    same = (r[:,0,:,:2]==r[:,1,:,:2]).all((1,2))
    same &= (end[:,0,keep]==end[:,1,keep]).all(1)
    assert same.shape==(n,) and (u[:,0,-10:]==u[:,1,-10:]).all()
    gap = end[:,0,5]-end[:,1,5]
    # Auxiliary T4-shaped plan is prerecorded, not re-estimated from clipped history.
    result = np.stack([simulate(end[:,side],p,cmd,gain)[0] for side in (0,1)],1)
    assert np.allclose(result[same & (gap==0),0],result[same & (gap==0),1],atol=0.,rtol=0.)
    for k in range(4):
        tol = np.quantile(abs(d["aa"][d["parent"]%4==k]),.95)
        for law in ("all","PD","backcalc","conditional","clamp","free"):
            ix = (ids%4==k)&((laws==law) if law!="all" else True)
            rows.append(panel("sustained_clip",k+1,result[ix],ids[ix],same[ix],ref[ix],tol,
                              gap[ix],same[ix],law))
    assert len(rows)==40 and len(np.unique(ids))==512
    table("memory",rows)
    for r in rows:
        if r["law"]=="all":
            print(*(r[k] for k in ("experiment","task","matched","nonzero_memory","change_strict",
                                   "change_tied","mean_forced_regret_mrad")))


if __name__=="__main__":
    main()
