"""AS-P12C offline one-stream servo control. No real motor interfaces or device I/O."""
import ctypes as ct
from dataclasses import dataclass
from pathlib import Path
import os
import subprocess
import sys
import time

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import p11_family as sim
from p11_family import WORK, H, load, digest, design, menus, simulate
from p11_physics import catalog
from rolling import Plant, TICKS

CUT = H-17
BANK = np.ascontiguousarray(catalog("known"))
SOURCE = HERE/"p12_core.cpp"
COMPILE = ["-std=c++17", "-O3", "-fPIC", "-shared", "-fopenmp", "-ffp-contract=off"]
STEPS = len(TICKS)
NS = 10**6
FIELDS = ("fit_ns", "base_ns", "extra_ns", "adjust_ns", "base_ready_ns", "full_ready_ns",
          "last_ns", "chosen", "backup", "raw", "status", "valid", "candidate", "cost",
          "w0", "w1", "w2", "w3", "b0", "b1", "b2", "b3")


@dataclass(frozen=True)
class Method:
    name: str
    mode: int
    hold: bool = False
    extra: bool = False


METHODS = [
    Method("G0", 0), Method("equal", 1), Method("prior", 2), Method("weight", 3),
    Method("bias", 4), Method("joint", 5), Method("held", 5, hold=True),
    Method("prior49", 2, extra=True), Method("weight49", 3, extra=True),
    Method("joint49", 5, extra=True),
]
TABLE = {m.name: m for m in METHODS}


def library(work):
    path = (work / f"core_{digest(SOURCE)[:12]}_{digest(sim.SRC)[:12]}.so").resolve()
    if not path.exists():
        tmp = path.with_suffix(f".{os.getpid()}.so")
        subprocess.run(["g++", "-I", str(sim.SRC.parent), *COMPILE, str(SOURCE), "-o", str(tmp)],
                       check=True)
        tmp.replace(path)
    lib = ct.CDLL(str(path))
    P, I = ct.c_void_p, ct.c_int
    for fn, args, restype in [
        ("p12_init", [P]*5, P), ("p12_prepare", [P,I,I,P,I], I),
        ("p12_expand", [P], None), ("p12_update", [P,P,I,P], I),
        ("p12_snapshot", [P]*4, None), ("p12_drop", [P], None),
        ("rollout", [I]*4+[P]*7, None),
    ]:
        f = getattr(lib, fn)
        f.argtypes, f.restype = args, restype
    # Use the exact compiled integrator also for the separate truth plant.
    # No pre-existing shared library, checkpoint or data file is modified.
    sim._LIB = lib.rollout
    return lib


def setup(n):
    """The scheduler and plant simulation are outside the model interface."""
    raw = load("validation")
    schedule = []
    for i in range(n):
        u, _, ref, _, _, _, rotation = design(512+i)
        schedule.append(u)
        if i % 4 == 3:
            index = slice(i*8, i*8+8)
            x = raw["rx"][index].copy()
            x[:, 177:, 1] = 1.e6
            a, g = menus(ref, 4, x, 0., rotation)
            np.testing.assert_array_equal(a, raw["plan"][index])
            np.testing.assert_array_equal(g, raw["gain"][index])
    schedule = np.concatenate(schedule)
    np.testing.assert_array_equal(schedule, raw["rx"][:len(schedule), :, 0])
    # Copy only exogenous plans, never parameters, parent labels or future q.
    visible = []
    for i in range(n*8):
        h = raw["rx"][i].copy()
        known = (h[:CUT].copy(), raw["plan"][i].copy(), raw["gain"][i].copy(),
                 raw["ref"][i].copy(), schedule[i, CUT:].copy())
        visible.append((known, h[CUT:].copy()))
    return visible, Plant(0, n*8)


class Observer:
    def __init__(self, lib, known, method):
        h, plan, gain, ref, committed = known
        if (h.shape != (CUT, 8) or plan.shape != (7, 200) or gain.shape != (7,)
                or ref.shape != (200,) or committed.shape != (17,)
                or not all(a.dtype == np.float64 and a.flags.c_contiguous for a in known)):
            raise ValueError("invalid controller input layout")
        self.lib, self.method = lib, method
        self.cmd = np.full(17, h[-1, 0]) if method.hold else committed
        self.info = np.empty(11)
        self.ptr = lib.p12_init(*(a.ctypes.data for a in (BANK, plan, gain, ref, h)))
        if not self.ptr:
            raise MemoryError("failed to allocate observer")

    def prepare(self, t, last):
        assert 0 <= last < 7 and t in TICKS
        candidate = self.lib.p12_prepare(self.ptr, int(t), last, self.cmd.ctypes.data, self.method.hold)
        assert 0 <= candidate < 7
        return candidate

    def expand(self):
        self.lib.p12_expand(self.ptr)

    def adjust(self, rx):
        assert rx.shape == (17, 8) and rx.dtype == np.float64 and rx.flags.c_contiguous
        return self.lib.p12_update(self.ptr, rx.ctypes.data, self.method.mode, self.info.ctypes.data)

    def snapshot(self, count):
        p, x = np.empty((4,16)), np.empty((4,19))
        moments = np.empty((4, count, 3))
        self.lib.p12_snapshot(self.ptr, p.ctypes.data, x.ctypes.data, moments.ctypes.data)
        return p, x, moments

    def close(self):
        if self.ptr:
            self.lib.p12_drop(self.ptr)
            self.ptr = None


def wait_until(at):
    left = at-time.perf_counter_ns()
    if left > 400000:
        time.sleep((left-200000)*1.e-9)
    while time.perf_counter_ns() < at:
        pass


def decide(primary, backup, base_ready, full_ready, service, base_service, budget):
    """All times relative to the issue slot. No stale choice carries over."""
    if full_ready <= 0 and service <= budget and 0 <= primary < 7:
        return primary, 0
    if base_ready <= 0 and base_service <= budget and 0 <= backup < 7:
        return backup, 1
    return -1, 2


def episode(env, lib, index, method, budget_ms, paced=False, ideal=False, fault=None):
    """Schedule offline computation on the 1 ms release clock.

    Profiles use durations measured by a monotonic host clock. Paced mode
    additionally enforces absolute releases and charges scheduling jitter.
    """
    pairs, template = env
    known, late = pairs[index]
    _, plan, gain, _, _ = known
    # Hidden state belongs to Plant only, and is never passed to Observer.
    plant = Plant.__new__(Plant)
    for key in ("x", "p", "noise", "sensor", "source", "stale"):
        setattr(plant, key, getattr(template, key)[index:index+1].copy())
    history = np.full((STEPS, len(FIELDS)), np.nan)
    truth = np.full(200, np.nan)
    prior_end = -18*NS
    tag = np.zeros(1, dtype=int)
    last = 0
    now = time.perf_counter_ns
    origin = now()+18*NS
    init = now()
    observer = Observer(lib, known, method)
    fit = now()-init
    try:
        for k, t in enumerate(TICKS):
            t = int(t)
            deadline = t*NS
            release = deadline-(17 if k else 18)*NS
            if paced:
                wait_until(origin+release)
            # One provisional G0 action can be queued before the heavier
            # expansion. If its own deadline expires, no action is issued.
            a = now()
            backup = observer.prepare(t, last)
            queue = [(k, backup)]
            b = now()
            if method.extra:
                observer.expand()
            c = now()
            base_service = (fit if not k else 0) + (b-a)
            consumed = base_service+(c-b)
            if fault is not None:
                base_service += fault[k][0]*NS
                consumed += fault[k][0]*NS
            if paced:
                base_ready = b-origin-deadline
                wait_until(origin+deadline-NS)
            else:
                start = max(release, prior_end)
                base_ready = start+base_service-deadline
            # Only at the final receive slot is the new 17-slot block visible.
            d = now()
            primary = observer.adjust(late)
            queue.append((k, primary))
            e = now()
            adjust = e-d + (fault[k][1]*NS if fault is not None else 0)
            if paced:
                prior_end = e-origin
            else:
                prior_end = max(start+consumed, deadline-NS)+adjust
            full_ready = prior_end-deadline
            # Equal per-service budgets after initialization, in addition to
            # (not in place of) the physical release and issue constraints.
            budget = (18 if not k else budget_ms)*NS
            assert queue[0][0] == queue[1][0] == k
            action, status = decide(queue[1][1], queue[0][1], base_ready, full_ready,
                                    consumed+adjust, base_service, budget)
            if ideal:
                action, status = primary, 0
            info = observer.info
            history[k] = [fit if not k else 0, b-a, c-b, adjust, base_ready, full_ready,
                          full_ready+NS, action, backup, primary, status, info[8], info[10],
                          info[9], *info[:8]]
            if status == 2:
                break
            # Simulation is separate from the solver. Its execution cost is
            # excluded in duration replay. Pacing charges elapsed loop time.
            count = min(17, 200-t)
            u = plan[action, t:t+count][None]
            measured, y = plant.step(tag, tag, t, u, gain[action:action+1], late[-1:,:])
            truth[t:t+count] = y[0]
            late = np.ascontiguousarray(measured[0])
            last = action
        return history, truth
    finally:
        observer.close()
