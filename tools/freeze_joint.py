"""AS-009JT. Save predictions before any labels are scored. Imported by joint_id."""
import hashlib
import time

from flax import serialization
import jax
import jax.numpy as j
import numpy as np

import causal_kernel as ck
import joint_dynamics as dyn


def digest(a):
    return hashlib.sha256(np.asarray(a, dtype="<f4").tobytes()).hexdigest()


def freeze(args):
    from joint_id import OUT, code, data, solver, STEPS
    hist, plans, original = data(False)
    plans = np.tile(plans, (2,1,1))
    logs = []
    wait_until = time.monotonic() + args.wait_seconds
    for group in ("query","gru","naid"):
        names = [m for m in args.models if (m if m in ("naid","gru") else "query")==group]
        if not names:
            continue
        init,run = solver(group)
        template = init(jax.random.key(1),hist[:1])
        infer = jax.jit(run)
        if group == "query":
            names = ["gray"] + names
        for name in names:
            for seed in ((0,) if name=="gray" else args.seed):
                stem = f"{name}_{seed}"
                extra = dict.fromkeys(("loss_1","loss_400","last50_mean","max_grad","train_seconds","weights_sha256"))
                w = template
                if seed:
                    checkpoint = OUT/(stem+".msgpack")
                    while not checkpoint.is_file():
                        if time.monotonic() > wait_until:
                            raise FileNotFoundError(stem)
                        time.sleep(3)
                    buf = checkpoint.read_bytes()
                    sha = hashlib.sha256(buf).hexdigest()
                    w = serialization.from_bytes(template, buf)
                    with np.load(OUT/(stem+".train.npz")) as meta:
                        assert str(meta["sha"])==sha
                        trace = meta["trace"]
                        assert trace.shape == (STEPS,2) and np.isfinite(trace).all()
                        extra.update(loss_1=trace[0,0],loss_400=trace[-1,0],
                                     last50_mean=trace[-50:,0].mean(),max_grad=trace[:,1].max(),
                                     train_seconds=float(meta["seconds"]),weights_sha256=sha)
                print("Freezing",stem,flush=True)
                mode = j.asarray(code(name))
                def forward(h,p):
                    return tuple(np.asarray(x) for x in infer(w,h,p,mode))
                n = 128
                # Compile on the same inference shape. No history labels.
                forward(hist[:n],plans[:n])
                start = time.monotonic()
                chunks = [forward(hist[t:t+n],plans[t:t+n]) for t in range(0,len(hist),n)]
                seconds = time.monotonic()-start
                f, state, z, prior = [np.concatenate(items) for items in zip(*chunks)]
                assert all(np.isfinite(a).all() for a in (f,state,z,prior))
                # Invariance to branch order, an unused request, and other batch members.
                ids = [0,9,301,1941,2304,2313,2605,4245]
                changed = plans[ids,::-1].copy()
                changed[:,:,-1] += .25
                alt = forward(hist[ids],changed)
                one = forward(hist[ids],changed[:,:1])
                permuted = np.max(abs(f[ids,::-1]-alt[0]))
                isolated = np.max(abs(f[ids,-1:]-one[0]))
                assert max(permuted,isolated)<1e-5, (permuted,isolated)
                assert np.max(np.abs(alt[1]-one[1])) < 1e-4
                f = f.reshape(2,2304,9,200)
                state = state.reshape(2,2304,8)
                choices = ck.rms(f.astype(float)-original[None,:,:1]).argmin(-1)
                values = dict(qhat=f,choice=choices,estimate=state,z=z,prior=prior)
                file = OUT/(stem+".npz")
                if file.exists() and not args.replace:
                    with np.load(file) as old:
                        for k,v in values.items():
                            np.testing.assert_array_equal(old[k],v)
                else:
                    np.savez(file, **values)
                params = sum(x.size for x in jax.tree.leaves(w)) if seed else 0
                logs.append(dict(model=name,seed=seed,declared_params=params,
                                 updates=STEPS if seed else 0,**extra,
                                 norm_mean_update=np.linalg.norm(z-prior,axis=-1).mean(),
                                 permuted_max_rad=permuted,single_max_rad=isolated,
                                 qhat_sha_f32=digest(f),estimate_sha_f32=digest(state)))
                print(stem, "seconds", seconds, "peak", permuted, isolated,flush=True)
    if len(logs)==16:
        ck.write_rows("joint_training.csv",logs)
