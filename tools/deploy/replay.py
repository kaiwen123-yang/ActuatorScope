"""Causal host replay. The only output queue is a local Python deque."""
import time
from collections import deque
from dataclasses import dataclass

import numpy as np

from servo import (
    BASE, BANK, STATIC, BOTH, OFF, STATE, WEIGHT, RLS, PRE, STEP, H, CYCLES, END,
    parent, initial, execute, observe, belief, rollout, outer, losses, cem,
)


@dataclass(frozen=True)
class Policy:
    name: str
    modes: int = 4
    menu: int = 7
    update: int = BOTH
    lead: int = 1
    batch: bool = False
    delayed: bool = False
    strategy: str = "fixed"
    faults: bool = False
    mean_q: bool = False
    repeat: bool = False


def suite():
    policies = [
        Policy("basic", strategy="basic"),
        *(Policy(f"menu_{k}x{m}", m, k) for m in (1, 4, 8) for k in (3, 7)),
        *(Policy(f"batch_{w}", lead=w, batch=True) for w in (1, 5, 12, 17)),
        Policy("delay", delayed=True, lead=12),
        Policy("single_gain", strategy="single"),
        Policy("mean_q", mean_q=True),
        Policy("no_update", update=OFF),
        Policy("repeat_no_data", update=OFF, repeat=True),
        Policy("state", update=STATE),
        Policy("weight", update=WEIGHT),
        Policy("rls", update=RLS),
        Policy("cem_full", strategy="full"),
        Policy("cem_screen", strategy="screen"),
    ]
    policies += [Policy(**{**p.__dict__, "faults": True, "name": p.name + "_fault"})
                 for p in policies if p.name in
                 ("batch_1", "batch_5", "batch_12", "batch_17", "delay", "menu_7x4",
                  "cem_full", "cem_screen")]
    return policies


def preload(i):
    p, r, cmd, packet, noise, normal = parent(i)
    plant = initial(1)[0]
    truth, y = np.full((2, END + 1), np.nan)
    truth[0] = y[0] = 0.
    execute(plant, p, cmd, noise, y, truth, 0, PRE)
    return p, r, cmd, packet, noise, normal, plant, truth, y


def clock(policy, k):
    issue = PRE + STEP * k
    if policy.delayed and k == 0:
        return issue - 1, 1
    if policy.delayed and k == 1:
        # First command is already held. The switched trajectory starts at
        # 617, reconstructed from observations <= 599 and the held command.
        return PRE - 1, STEP
    return issue - policy.lead, policy.lead


def fallback(r, cmd, issue):
    # Simulated local shaping only. No verified device fallback is assumed.
    return .28 * cmd[issue-1] + .72 * outer(r, 0, r[0], BASE)


def injected(i, k):
    # Deliberate consecutive stalls and short spikes, common to every path.
    phase = (5 * i + k) % 23
    return (20., 20., 13., 6., 2., 2.)[phase] if phase < 6 else .55


def decision_reason(age, valid, duration, budget):
    if not valid:
        return "invalid"
    if age > 28:
        return "stale"
    if duration > budget:
        return "late"
    return "ok"


def choose(z, w, r, policy, normal, audit):
    if policy.strategy in ("screen", "full"):
        return cem(z, w, r, normal, policy.strategy == "screen", audit)
    a = STATIC[:policy.menu]
    y = rollout(z, w, r, a)
    cost = losses(y, w, r, policy.mean_q)
    if policy.repeat:
        # Compute-only control. Do not assimilate the held-out suffix.
        cost = losses(rollout(z, w, r, a), w, r, policy.mean_q)
    j = cost.argmin()
    return a[j].copy(), cost[j], 0., 0, 0, 0.


def episode(i, policy, *, trace=False, audit=True, realtime=False, verify=False):
    """Roll an independent closed loop; realtime means measured software budget.

    The default score uses no injected compute delays except in *_fault.
    Packet arrivals and outages are common draws, but y depends on the
    actual prior decisions. No truth or plant parameter is supplied to choose.
    """
    p, ref, cmd, packet, noise, normal, plant, truth, y = preload(i)
    queue = deque(maxlen=1)
    x, last, rx = initial(policy.modes), 0, 0
    stages = np.zeros((CYCLES, 4), np.int64)
    ticks = []
    selected = None
    for k in range(CYCLES):
        issue = PRE + k * STEP
        cut, budget = clock(policy, k)
        r = ref[issue:issue+H+20]
        # For the streaming path all earlier packets have already been
        # assimilated when the final slot arrives. Report this cost separately.
        a = time.perf_counter_ns()
        if policy.batch:
            x, last, rx = initial(policy.modes), 0, 0
            accepted = 0
        else:
            last, accepted = observe(x, cmd, packet, y, rx, cut-1, last, policy.update)
            rx = cut
        b = time.perf_counter_ns()
        last, n = observe(x, cmd, packet, y, rx, cut, last, policy.update)
        rx = cut + 1
        z, w = belief(x, cmd, last, issue)
        old = issue - last
        valid = (last > 0 and np.isfinite(z).all() and np.isfinite(w).all())
        fixed = policy.strategy == "basic" or (policy.delayed and k == 0)
        c = time.perf_counter_ns()
        action, score, err, miss, flip, loss = BASE, 0., 0., 0, 0, 0.
        ran = False
        if valid and old <= 28 and not fixed:
            if selected is None or policy.strategy != "single":
                action, score, err, miss, flip, loss = choose(z, w, r, policy, normal[k], audit)
                ran = True
            else:
                action = selected
            valid = np.isfinite(score) and np.isfinite(action).all()
        d = time.perf_counter_ns()
        backup = fallback(r, cmd, issue)
        proposal = outer(r, 0, float(w @ z[:, 0]), action) if valid and not fixed else backup
        queue.append((issue, proposal))
        e = time.perf_counter_ns()
        simulated = injected(i, k) if policy.faults else 0.
        duration = (e - b) * 1e-6 if realtime else simulated
        reason = "basic" if fixed else decision_reason(old, valid, duration, budget)
        # Never move an expired candidate into the next cycle.
        tag, u = queue.popleft()
        if tag != issue:
            raise RuntimeError("stale decision")
        if reason != "ok":
            u = backup
        elif policy.strategy == "single" and selected is None:
            selected = action.copy()
        stages[k] = (b-a, c-b, d-c, e-d)
        if verify:
            full = initial(policy.modes)
            tail, _ = observe(full, cmd, packet, y, 0, cut, 0, policy.update)
            assert tail == last
            np.testing.assert_array_equal(x, full)
            np.testing.assert_array_equal(z, belief(full, cmd, last, issue)[0])
        if trace:
            ticks.append(dict(parent=i, tick=k, issue=issue, cut=cut, source=last,
                              age=old, budget=budget, duration=duration,
                              valid_slots=accepted+n, reason=reason, gain=action[0],
                              lead=action[1], proposal=proposal, applied=u, score=score,
                              solves=int(ran), kernel_mae_sum=err, screen_miss=miss,
                              fast_flip=flip, screen_gap_sum=loss))
        cmd[issue:issue+STEP] = u
        execute(plant, p, cmd, noise, y, truth, issue, issue+STEP)
    residual = truth[PRE+1:] - ref[PRE+1:END+1]
    if not np.isfinite(residual).all() or not np.isfinite(cmd).all():
        raise ArithmeticError("nonfinite simulation")
    values = dict(parent=i, rmse=np.sqrt(np.mean(residual**2)),
                  peak=np.max(np.abs(residual)), end_rms=np.sqrt(np.mean(residual[-STEP:]**2)),
                  tv=np.abs(np.diff(cmd[PRE-1:])).sum())
    return values, ticks, stages


def sample(i, modes, plans):
    _, ref, cmd, packet, _, _, _, _, y = preload(i)
    x = initial(modes)
    last, _ = observe(x, cmd, packet, y, 0, PRE-1, 0, BOTH)
    z, w = belief(x, cmd, last, PRE)
    return z, w, ref[PRE:PRE+H+20], STATIC[:plans].copy()


def self_test():
    p, ref, cmd, packet, _, normal, _, _, y = preload(6)
    for m in (1, 4, 8):
        z, w, r, actions = sample(6, m, 7)
        y0 = rollout(z, w, r, actions)
        for j in range(m):
            delay = int(BANK[j, 4])
            np.testing.assert_array_equal(np.ptp(y0[:, j, :delay], axis=0), 0.)
        idx = [4, 2, 2, 1, 0]
        np.testing.assert_array_equal(y0[idx], rollout(z, w, r, actions[idx]))
        x1, x2 = initial(m), initial(m)
        l1, _ = observe(x1, cmd, packet, y, 0, PRE-17, 0, BOTH)
        poison = y.copy()
        poison[l1+1:] = np.nan
        l2, _ = observe(x2, cmd, packet, poison, 0, PRE-17, 0, BOTH)
        assert l1 == l2
        np.testing.assert_array_equal(x1, x2)
        # Duplicates/out-of-order packets have zero impact.
        extra = packet.copy()
        extra[PRE-16:PRE] = l1
        assert observe(x2, cmd, extra, y, PRE-16, PRE-1, l1, BOTH) == (l1, 0)
        np.testing.assert_array_equal(x1, x2)
        # At switch time the actual first command must be in every queue.
        stale = belief(x1, cmd, l1, PRE)[0]
        cmd[PRE:PRE+STEP] = fallback(r, cmd, PRE)
        new = belief(x1, cmd, l1, PRE + STEP)[0]
        np.testing.assert_array_equal(new[:, 4:8], cmd[PRE])
        assert not np.array_equal(stale, new)
        for screen in (False, True):
            a = cem(z, w, r, normal[0], screen, True)
            b = cem(z, w, r, normal[0], screen, False)
            np.testing.assert_array_equal(a[0], b[0])
            assert a[1] == b[1]
    a, ta, _ = episode(0, Policy("stream"), trace=True, verify=True)
    b, tb, _ = episode(0, Policy("batch", batch=True), trace=True)
    assert a == b and all(u["applied"] == v["applied"] for u, v in zip(ta, tb))
    assert any(t["reason"] == "stale" for t in ta)
    assert decision_reason(1, True, 1., 1.) == "ok"
    assert decision_reason(1, True, 1.01, 1.) == "late"
    assert decision_reason(1, False, .1, 1.) == "invalid"
    delayed = episode(3, Policy("delay", delayed=True, lead=12), trace=True, verify=True)[1]
    assert delayed[1]["source"] == delayed[0]["source"]
    assert delayed[1]["issue"] == PRE + STEP and delayed[1]["budget"] == STEP
    print("PASS queues, masks, cache, switch, CEM audit invariance, branch order, rejection.")


if __name__ == "__main__":
    self_test()
