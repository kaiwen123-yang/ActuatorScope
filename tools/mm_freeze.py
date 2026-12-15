"""AS-009MP. Confirm inference reads history and plans only."""
import hashlib
import time
import jax
import jax.numpy as j
import numpy as np
from flax import serialization
import causal_kernel as ck
import mm_physics as dyn
import mm_train as tr


def digest(x):
    return hashlib.sha256(np.ascontiguousarray(x,dtype="<f4").tobytes()).hexdigest()


def batches(fn, *arrays):
    n=len(arrays[0])
    assert n%128==0
    parts=[jax.device_get(fn(*(x[i:i+128] for x in arrays))) for i in range(0,n,128)]
    return tuple(np.concatenate(items) for items in zip(*parts))


def freeze(args):
    assert jax.config.jax_default_matmul_precision=="highest"
    pred=tr.BASE/"pred"
    pred.mkdir(exist_ok=True,parents=True)
    h,p,reference=tr.data("confirm")
    p=np.tile(p,(2,1,1))
    prep=tr.prepare(h)
    stop=time.monotonic()+args.wait_seconds
    rows=[]
    def save(name,seed,q,est,z,weights=None,meta=None,checks=None):
        q=q.reshape(2,768,9,200)
        est=est.reshape(2,768,8)
        choice=ck.rms(q.astype(float)-reference[None,:,:1]).argmin(-1)
        values=dict(qhat=q,estimate=est,choice=choice,z=z)
        assert all(np.isfinite(a).all() for a in values.values())
        path=pred/f"{name}_{seed}.npz"
        if path.exists() and not args.replace:
            with np.load(path,allow_pickle=False) as stored:
                for key,val in values.items():
                    np.testing.assert_array_equal(val,stored[key])
        else:
            np.savez(path,**values)
        reg=dict.fromkeys(("params","steps","seconds","initial_loss","last_loss",
                            "last50_mean","max_preclip","weights_sha","permutation","isolated"))
        if meta is not None:
            trace=meta["trace"]
            assert trace.shape==(tr.STEPS,2) and np.isfinite(trace).all()
            reg.update(params=int(meta["params"]),steps=tr.STEPS,seconds=float(meta["seconds"]),
                       initial_loss=trace[0,0],last_loss=trace[-1,0],last50_mean=trace[-50:,0].mean(),
                       max_preclip=trace[:,1].max(),weights_sha=str(meta["sha"]),
                       permutation=checks[0],isolated=checks[1])
        rows.append(dict(model=name,seed=seed,**reg,qhat_sha_f32=digest(q),
                         estimate_sha_f32=digest(est),latent_sha_f32=digest(z)))
        print("frozen",name,seed,"checks",checks,flush=True)

    fixed=jax.jit(jax.vmap(dyn.analytic))
    (solutions,)=batches(lambda h:(fixed(h),),h)
    forward=jax.jit(jax.vmap(dyn.forecast))
    for i,name in enumerate(("gray2","gray6","wide2","wide6")):
        z=solutions[:,i]
        q,est,_=batches(forward,z,h,p)
        save(name,0,q,est,z)
    telemetry=[]
    for group in ("query","gru","naid","basis"):
        names=[m for m in args.models if tr.family(m)==group]
        if group=="query" and "full" in names and not args.skip_constant:
            names.append("constant")
        if not names:
            continue
        init,network=tr.network(group)
        template=init(jax.random.key(0),h[:1])
        evaluate=jax.jit(network)
        for name in names:
            for seed in args.seed:
                stem=f"{name}_{seed}"
                file=tr.WEIGHTS/(stem+".msgpack")
                while not file.is_file():
                    if time.monotonic()>stop:
                        raise FileNotFoundError(file.name)
                    time.sleep(2)
                buf=file.read_bytes()
                w=serialization.from_bytes(template,buf)
                def compute(h,p,*inputs):
                    return evaluate(w,h,inputs,p,j.asarray(tr.code(name)))
                q,state,_,z,prior,reg,damping,precision=batches(compute,h,p,*prep)
                # Order, unobserved last command and isolated execution.
                ix=[0,7,18,401,768,775,786,1169]
                ps=p[ix,::-1].copy()
                ps[:,:,-1]-=.2
                alt=compute(h[ix],ps,*(x[ix] for x in prep))
                one=compute(h[ix],ps[:,:1],*(x[ix] for x in prep))
                diff=np.max(abs(q[ix,::-1]-np.asarray(alt[0])))
                single=np.max(abs(q[ix,-1:]-np.asarray(one[0])))
                assert max(single,diff)<1e-5, (name,diff,single)
                with np.load(tr.WEIGHTS/(stem+".npz")) as meta:
                    assert str(meta["sha"])==hashlib.sha256(buf).hexdigest()
                    save(name,seed,q,state,z,w,meta,(diff,single))
                for v,view in enumerate(("nominal","stress")):
                    sl=slice(768*v,768*(v+1))
                    for key,a in (("center",prior),("fitted",z),("reg",reg),("damping",damping),
                                  ("precision",precision),("confidence",prep[3])):
                        for column in range(a.shape[1] if key!="precision" else 2):
                            x=a[sl,column::2] if key=="precision" else a[sl,column]
                            telemetry.append(dict(model=name,seed=seed,view=view,field=key,coord=column,
                                                  minimum=x.min(),mean=x.mean(),maximum=x.max(),sd=x.std()))
    if args.models==["basis"] and len(rows)==7:
        ck.write_rows("mm_basis.csv",rows[4:])
    if len(rows)==25:
        ck.write_rows("mm_training.csv",rows)
        ck.write_rows("mm_modulation.csv",telemetry)
