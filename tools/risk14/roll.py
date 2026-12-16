"""Opening-only substitution and genuine receding feedback, sharing equal executed prefixes."""
from time import perf_counter_ns as clock

import numpy as np

from .gate import P, LOOP, check, digest, pin, read


def plant_for(ctx, d, i):
    p = ctx.plant(d, i)
    # Fresh noise for this root. All methods and both paired histories share
    # this exogenous stream, never measurements from a different action path.
    r = np.random.default_rng([P["evaluation"], 2, int(d["parent"][i]), i%8//2])
    p.source = np.maximum.accumulate(np.arange(200)-r.integers(1,4,200))
    p.stale = np.diff(p.source, prepend=-1)==0
    p.stale[:3], p.stale[3] = True, False
    p.noise = r.normal(0.,.15,(200,2))
    return p


def replay(ctx, d, actions, y):
    """Independent plant propagation from the saved initial states and actual commands."""
    n = len(LOOP)
    cut, par, u, gain = (np.repeat(d[k], n, axis=0) for k in ("cut","params","plan","gain"))
    index = np.arange(len(cut))
    for k, t in enumerate(range(0,200,17)):
        a = actions[:,:,k].ravel()//7
        pred, state, _ = ctx.menu.fam.simulate(cut, par, u[index,a,t:t+17][:,None], gain[index,a,None])
        np.testing.assert_array_equal(pred[:,0], y.reshape(-1,200)[:,t:t+17])
        cut = state[:,0]


def trajectory(ctx, d, i, commit, gate, expected):
    task = int(d["parent"][i])%4
    rx, plan, gain, ref = (d[k][i] for k in ("rx","plan","gain","ref"))
    first = ctx.observer(ctx.engine, rx[:P["cut"]], plan, gain, ref, commit, cut=P["cut"])
    groups = [(list(range(len(LOOP))), first, plant_for(ctx,d,i), 0, rx[P["cut"]:])]
    data = np.full((len(LOOP),12,5), -1, dtype=np.int64)
    y = np.full((len(LOOP),200),np.nan)
    timings = []
    for k, t in enumerate(range(0,200,17)):
        expanded = []
        for methods, m, plant, last, received in groups:
            target = ref[np.minimum(t+np.arange(200),199)]*1000
            start = clock()
            m.prepare(t,last)
            ready = clock()
            use_bridge = k == 0 or any(LOOP[h] in ("bridge","guard") for h in methods)
            if use_bridge:
                gn, signed, bill = ctx.proposals(m,received,target)
                predicted = clock()
                bridge = int(bill.argmin())
                tick = clock()
                safe, _, gap = gate(task, gn, bill)
                finish = clock()
                timings.append((ready-start, predicted-ready, finish-tick, finish-start))
                if k == 0:
                    # Same CPU single-example precision used for both stages.
                    check(gn == expected["gn"][i] and signed == expected["signed"][i], "opening physics")
                    np.testing.assert_array_equal(bill, expected["bill"][i])
            else:
                m.update(received)
                gn = int(m.indices[1])
                bridge, safe, gap = -1, -1, -1.
            by_action = {}
            for h in methods:
                name = LOOP[h]
                if k > 0 and name.endswith("_first"):
                    name = "gn"
                a = {"gn":gn, "bridge":bridge, "guard":safe}[name.removesuffix("_first")]
                check(0 <= a < 49, "controller output")
                data[h,k] = (a, gn, bridge, safe, int(0 <= gap <= P["tie"]))
                by_action.setdefault(a//7, []).append(h)
            # Copy before execution. Only the actual first 17 ms survive into
            # an observer's next step; the second proposal is never forced.
            branches = [(m,plant)]+[(m.fork(),plant.fork()) for _ in range(len(by_action)-1)]
            for (a, group), (child, true_plant) in zip(by_action.items(), branches):
                packet, out = true_plant.step(a)
                y[group, t:t+len(out)] = out
                if k == 11:
                    child.close()
                else:
                    expanded.append((group,child,true_plant,a,packet))
        groups = expanded
    check(np.isfinite(y).all(), "missing rollout")
    return data, y, np.asarray(timings,dtype=np.int64)


def closed(ctx, pilot):
    from .run import native, heartbeat, atomic
    gate = native(ctx.work,ctx.weights[1],ctx.calibration()["guard"])
    folder = ctx.work/"roll"
    folder.mkdir(exist_ok=True)
    source = ctx.work/"evaluation"
    before = read(source/"set.done")
    check(before["exit"] == 0 and before["parents"] == P["parents"], "lock opening scores first")
    pieces = []
    for start in range(0,8 if pilot else P["loop_parents"],8):
        p = folder/f"part_{start:04}.npz"
        marker = p.with_suffix(".done")
        original = source/p.name
        row = before["blocks"][start//8]
        check(row["sha"] == digest(original), "old first action")
        cfg = dict(begin=start, initial=row["sha"], lock=digest(ctx.work/"calibration.lock"),
                   protocol=ctx.frozen, loop=LOOP)
        if not marker.exists():
            d, order = ctx.make("evaluation",start,8)
            with np.load(original, allow_pickle=False) as z:
                expected = {k:z[k] for k in ("gn","signed","bill")}
            tmp = [trajectory(ctx,d,i,order[i],gate,expected) for i in range(64)]
            trace, y, timings = zip(*tmp)
            trace, y = np.stack(trace), np.stack(y)
            replay(ctx, d, trace[:,:,:,0], y)
            rms = np.sqrt(np.mean((y-d["ref"][:,None])**2, axis=-1))*1000
            atomic(p, trace=trace.astype("i1"), rms=rms, measured=np.concatenate(timings))
            pin(marker, dict(start=start, split="roll", sha=digest(p), config=cfg, exit=0))
            print("causal",start+8,rms.mean(0),flush=True)
        ref = read(marker)
        check(ref["config"] == dict(cfg,loop=list(LOOP)) and ref["exit"] == 0 and
              ref["sha"] == digest(p), "rolling checkpoint")
        pieces.append(ref)
        heartbeat(folder,"roll",start+8)
    if not pilot:
        pin(folder/"set.done", dict(parents=P["loop_parents"], blocks=pieces, exit=0))
