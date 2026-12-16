"""Cross-check cache arithmetic, packet availability, branch identity and timing."""
from pathlib import Path
import tempfile

import numpy as np

from p12_runtime import (setup, library, Observer, TABLE, simulate, CUT, STEPS,
                         decide, episode, FIELDS)
from p11_physics import select, refine, history


def check(env, lib, n=32):
    pairs = env[0]
    rng = np.random.default_rng(12121603)
    for i in range(n):
        known, suffix = pairs[i]
        h, plan, gain, ref, committed = known
        x = np.empty((1, 240, 8))
        x[0, :CUT] = h
        x[0, CUT:] = np.nan
        # No telemetry or command from the late record is needed for these
        # branches. Only the separately committed open-loop target is used.
        m = Observer(lib, (x[0,:CUT], plan, gain, ref, committed), TABLE["joint49"])
        try:
            backup = m.prepare(0, 0)
            p, state, seven = m.snapshot(7)
            m.expand()
            _, _, extended = m.snapshot(49)
            np.testing.assert_allclose(extended[:, ::8], seven, rtol=1.e-12, atol=1.e-8)
            x[0, CUT:] = h[-1]
            x[0, CUT:, 0] = committed
            x[0, CUT:, 4] = 1.
            top = select(x, "known", 4)
            top[:1] = refine(x, top[:1])
            np.testing.assert_allclose(p, top, rtol=1.e-14, atol=1.e-14)
            z = history(np.repeat(x, 4, axis=0), top)[0]
            np.testing.assert_allclose(z, state, rtol=1.e-13, atol=1.e-12)
            # Explicitly replay ALL 49 branches with independent C++ calls.
            q1, end, _ = simulate(z, top, np.repeat(plan[None,:,:17],4,0), np.repeat(gain[None],4,0))
            q2 = simulate(end.reshape(-1,19), np.repeat(top,7,0),
                          np.repeat(plan[None,:,17:],28,0), np.repeat(gain[None],28,0))[0]
            trajectories = np.concatenate([np.repeat(q1, 7, 1), q2.reshape(4,49,183)], -1)
            error = 1000*(trajectories-ref)
            kernel = np.exp(-(np.arange(200)+1)/45.)
            b = rng.uniform(-8.,8.,(4,1,1))
            formula = extended[:,:,0]+extended[:,:,1]*b[...,0]+extended[:,:,2]*b[...,0]**2
            np.testing.assert_allclose(formula/200, np.mean((error+b*kernel)**2,-1), rtol=1.e-11, atol=1.e-8)
            assert backup == seven[0,:,0].argmin()
            action = m.adjust(suffix)
            w, offset = m.info[:4], m.info[4:8]
            direct = w@np.sqrt(np.mean((error+offset[:,None,None]*kernel)**2,-1))
            assert action == direct.argmin()//7
            np.testing.assert_allclose(m.info[9], direct.min(), rtol=1.e-10)
            _, _, unchanged = m.snapshot(49)
            np.testing.assert_array_equal(extended, unchanged)
            invalid = suffix.copy()
            invalid[:, 4] = 1.
            invalid[:, [1,5]] = np.nan
            m.adjust(invalid)
            assert m.info[8] == 0 and not m.info[4:8].any()
        finally:
            m.close()
    # No late fallback can be sent, and a late correction is discarded.
    assert decide(1, 2, -1, 0, 100, 1, 100) == (1, 0)
    assert decide(1, 2, -1, 1, 100, 1, 100) == (2, 1)
    assert decide(1, 2, 1, 2, 100, 1, 100) == (-1, 2)
    assert decide(1, 2, -1, -1, 101, 1, 100) == (2, 1)
    fault = np.zeros((STEPS,2))
    fault[1,1] = 3.
    fault[3,0] = 30.
    h, q = episode(env, lib, 0, TABLE["joint"], 17, fault=fault)
    assert h[1,FIELDS.index("status")] == 1
    assert h[3,FIELDS.index("status")] == 2
    assert np.isnan(q[51:]).all() and np.isfinite(q[:51]).all()
    print(f"PASS {n} causal prefixes, {n*49*4} independent response checks, tied counts, timeouts.")


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as tmp:
        check(setup(4), library(Path(tmp)))
