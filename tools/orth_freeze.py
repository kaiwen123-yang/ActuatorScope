"""Freeze the matched physical observers before loading any confirmation target."""
import argparse
import hashlib
import time
import jax
import jax.numpy as j
import numpy as np
from flax import serialization
from scipy.io import loadmat
import causal_kernel as ck
import mm_train as mm
import mm_physics as dyn
import orth_train as tr
from mm_freeze import batches,digest


def inputs():
    x=loadmat(tr.BASE/"confirm_inputs.mat",variable_names=["past","stress","plan"])
    rows=ck.read_rows("orth_manifest.csv")
    assert len(rows)==1536
    for i,row in enumerate(rows):
        assert int(row["local_column"])==i+1
        for key in ("past","stress","plan"):
            a=x[key][:,i] if key=="plan" else x[key][:,:,i]
            assert ck.digest(a)==row[key+"_sha256"]
    h=np.concatenate([x[k][-120:,:6,:].transpose(2,0,1) for k in ("past","stress")])
    plan=x["plan"].transpose(1,2,0)
    return h,np.tile(plan[...,(np.arange(200)//17)*17],(2,1,1)),plan[:,0].astype(float)


def calibration(active):
    if not active:
        return np.zeros((3072,6),"f"),None
    with np.load(tr.BASE/"selected_probes.npz") as z:
        cal=z[active]
        ids=z[active+"_ids"]
    assert cal.shape==(2,384,6) and ids.shape==(2,384)
    return np.repeat(cal.reshape(-1,6),4,axis=0),np.repeat(ids,4,axis=1)


def calibrated_gray(z,h,cal):
    target=j.pad(cal[:3],(8,4))
    strength=j.pad(cal[3:],(8,4))
    def step(z,_):
        r,J=dyn.linearize(z,h)
        reg=.5+strength
        return dyn.solve(z,r,J,target*strength/reg,j.ones(96),reg,j.full(15,.75),j.ones(15)),None
    two=step(z,None)[0]
    six=jax.lax.scan(step,two,None,length=4)[0]
    return two,six


def main(args):
    h,plan,ref=inputs()
    out=tr.BASE/("active" if args.active else "pred")
    out.mkdir(exist_ok=True,parents=True)
    prep=mm.prepare(h)
    projectors=tr.projectors(prep)
    deadline=time.monotonic()+args.wait_seconds
    entries=[]
    def save(m,s,f,est,z,ids,sha="",parameters=0,seconds=0.,peak=0.,coupling=0.):
        f=f.reshape(2,1536,9,200)
        est=est.reshape(2,1536,8)
        choice=ck.rms(f.astype(float)-ref[None,:,None]).argmin(-1)
        vals=dict(qhat=f,choice=choice,estimate=est,z=z)
        if ids is not None:
            vals["probe"]=ids
        assert all(np.isfinite(a).all() for a in vals.values())
        path=out/f"{m}_{s}.npz"
        if path.exists():
            with np.load(path) as cache:
                for key,a in vals.items():
                    np.testing.assert_array_equal(cache[key],a)
        else:
            np.savez(path,**vals)
        entries.append(dict(model=m,seed=s,params=parameters,seconds=seconds,
                            max_permute_rad=peak,max_coupling=coupling,weights_sha=sha,
                            qhat_sha=digest(f),estimate_sha=digest(est),z_sha=digest(z)))
        print("Frozen",m,s,peak,coupling,flush=True)

    if args.active:
        cal,ids=calibration("active")
        two,six=batches(jax.jit(jax.vmap(calibrated_gray)),prep[0],h,cal)
        forward=jax.jit(jax.vmap(dyn.forecast))
        for name,x in (("wide2",two),("wide6",six)):
            f,est,_=batches(forward,x,h,plan)
            save(name,0,f,est,x,ids)
    models=("both","fixed","random","old","gru","naid") if args.active else tr.NAMES
    for group in ("query","gru","naid"):
        init,run=tr.network(group)
        template=init(jax.random.key(0),h[:1])
        evaluate=jax.jit(run)
        for m in models:
            if tr.family(m)!=group:
                continue
            name="both" if m in ("fixed","random") else m
            mode=tr.factors(name)[0]
            Q=projectors[:,mode]
            cal,ids=calibration((m if m in ("fixed","random") else "active") if args.active else None)
            info=(*prep,Q)
            for seed in tr.SEEDS:
                model="full" if name=="old" else name
                root=mm.WEIGHTS if name=="old" else tr.WEIGHTS
                file=root/f"{model}_{seed}.msgpack"
                while not file.exists():
                    if time.monotonic()>deadline:
                        raise FileNotFoundError(file.name)
                    time.sleep(2)
                data=file.read_bytes()
                sha=hashlib.sha256(data).hexdigest()
                params=serialization.from_bytes(template,data)
                with np.load(file.with_suffix(".npz")) as a:
                    assert str(a["sha"])==sha and len(a["trace"])==400 and np.isfinite(a["trace"]).all()
                    size,seconds=int(a["params"]),float(a["seconds"])
                def predict(h,p,c,*inputs):
                    return evaluate(params,h,inputs,p,None,c)
                f,state,_,z,center=batches(predict,h,plan,cal,*info)
                ix=np.asarray([0,15,18,703,1536,1551,1554,2239])
                alt=plan[ix,::-1].copy()
                alt[:,:,-1]+=.2
                check=predict(h[ix],alt,cal[ix],*(a[ix] for a in info))
                peak=np.max(abs(np.asarray(check[0])-f[ix,::-1]))
                assert peak<1e-5
                # Normalized residual component outside the protected subspace.
                coupling=np.max(abs(z[:,11:]-np.einsum("bij,bj->bi",Q,z[:,11:])))
                assert coupling<2e-5
                save(m,seed,f,state,z,ids,sha,size,seconds,peak,coupling)
    ck.write_rows("active_training.csv" if args.active else "orth_training.csv",entries)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--wait-seconds",type=int,default=0)
    parser.add_argument("--active",action="store_true")
    main(parser.parse_args())
