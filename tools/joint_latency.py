"""Diagnostic batch-one timings on the shared two-inertia model family."""
from time import perf_counter
import numpy as np
import jax
import jax.numpy as j
from flax import serialization
import causal_kernel as ck
import joint_dynamics as dyn
from joint_id import data, encoder, OUT


def runner(model, count, h):
    if model != "gray":
        init, apply = encoder(model)
        params = serialization.from_bytes(init(jax.random.key(1),h[:1]),
                                          (OUT/f"{model}_5101.msgpack").read_bytes())
    else:
        params = ()

    def one(w, x, p, ref):
        z = j.zeros(dyn.D) if model=="gray" else j.tanh(apply(w,x[None]))[0]
        fit = dyn.refine(z,x,count) if count else z
        forecast, state = dyn.estimate(fit,x,p)
        return forecast,state,j.argmin(j.mean((forecast-ref)**2,axis=1))

    return jax.jit(one),params


def main():
    assert jax.default_backend()=="gpu" and jax.config.jax_default_matmul_precision=="highest"
    # Training-independent benchmark. No ground-truth responses.
    h, p, r = data(False)
    ids = np.random.default_rng(43021).choice(len(h),140,replace=False)
    batch = [(jax.device_put(h[k]), jax.device_put(p[k%len(p)]),
              jax.device_put(r[k%len(r),0].astype("f"))) for k in ids]
    jax.block_until_ready(batch)
    rows=[]
    for model,n in (("gray",2),("gray",6),("refine",2),("refine",6),("gru",2),("naid",2)):
        fn, weights = runner(model,n,h)
        weights = jax.device_put(weights)
        durations=[]
        for k,args in enumerate(batch):
            start=perf_counter()
            pred,_,_ = jax.block_until_ready(fn(weights,*args))
            ms = 1000*(perf_counter()-start)
            if k>=20:
                durations.append(ms)
            if k==0:
                assert np.isfinite(np.asarray(pred)).all() and pred.shape==(9,200)
        rows.append(dict(model=model,iterations=n,seed=(0 if model=="gray" else 5101),
                         warmups=20,samples=120,batch=1,branches=9,p50_ms=np.median(durations),
                         p95_ms=np.percentile(durations,95),maximum_ms=max(durations),
                         over17ms=int(np.sum(np.asarray(durations)>17.))))
        print(rows[-1],flush=True)
    ck.write_rows("joint_latency.csv",rows)


if __name__ == "__main__":
    main()
