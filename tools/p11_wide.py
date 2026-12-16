"""Run the frozen P07 observer on the new histories. Only the menu adapter is new."""
from pathlib import Path
import time

import jax
import jax.numpy as j
import numpy as np
import mm_physics as dyn
from p11_family import WORK, NAMES, load


def rollout(z, h, plans, gains):
    _, x, mat, theta = dyn.history(z, h)

    def branch(plan, gain):
        def advance(carry, inputs):
            x, pending, last, hold = carry
            tick, r = inputs
            adjust = j.clip(r+gain*(r-last), -.34, .34)
            issued = j.where(gain==0, r, j.where(tick%17==0, adjust, hold))
            nxt = dyn.step(x, pending, mat, theta[1], z[11:])
            return (nxt, issued, x[0], issued), nxt[2]

        # P07 estimates a one-tick delay. Compute only from predicted states.
        return jax.lax.scan(advance, (x, h[-1, 0], h[-1, 1], h[-1, 0]),
                            (j.arange(200), plan))[1]
    return jax.vmap(branch)(plans, gains)


def one(h, p, g):
    z, r, _, info, unique, total = dyn.prepare(h)
    f = j.arcsinh(r.reshape(6,8,2))
    summary = j.concatenate([f.mean(1), j.abs(f).mean(1)], -1).ravel()
    f80 = j.concatenate([summary, z[:11], info, unique/6, total/8])
    narrow, _, wide2, wide6 = dyn.analytic(h)
    ys = jax.vmap(lambda w: rollout(w,h,p,g))(j.stack([narrow, wide2, wide6]))
    return ys, f80


def main():
    jax.config.update("jax_default_matmul_precision", "highest")
    step = jax.jit(jax.vmap(one))
    print(jax.__version__, jax.devices(), flush=True)
    for split in ("pilot", *NAMES):
        data = load(split)
        h = data["rx"][:, -120:, :6]
        start = time.monotonic()
        outputs = []
        for i in range(0,len(h),128):
            batch = [a[i:i+128].astype("f") for a in (h,data["plan"],data["gain"])]
            outputs.append(jax.device_get(step(*batch)))
        y, f80 = map(np.concatenate,zip(*outputs))
        assert y.shape == (len(h),3,7,200) and f80.shape == (len(h),80)
        assert np.isfinite(y).all() and np.isfinite(f80).all()
        assert (y[:,:,:,0]==y[:,:,:1,0]).all()
        np.savez(WORK/f"{split}_wide.npz", G1=y[:,0],wide2=y[:,1],wide6=y[:,2], f80=f80)
        print(split, len(h), "OK",time.monotonic()-start,flush=True)


if __name__ == "__main__":
    main()
