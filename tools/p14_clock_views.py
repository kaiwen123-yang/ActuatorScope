"""AS-P14I. Receiver-side processing, without pair IDs, goals or simulator states.

Input columns in bare records are sent position, received position, Iq, quantum.
An explicit optional source stamp is required for source-grid processing.
The entire batch dimension consists of independent, anonymous streams.
"""
from typing import NamedTuple

import numpy as np

UNSTAMPED = ("arrival", "thin0", "thin1", "thin2")
STAMPED = ("timestamp", "grid1", "grid2", "grid3")
BUFFERED = ("fifo1", "fifo2", "fifo3")
METHODS = UNSTAMPED + STAMPED + BUFFERED


class View(NamedTuple):
    tape: np.ndarray
    valid: np.ndarray
    observed: np.ndarray
    support: np.ndarray
    schedule: np.ndarray
    interpolated: np.ndarray


def take(a, index):
    return np.take_along_axis(a, index.clip(min=0), axis=1)


def encode(u, quantum, q, current, valid, stamp, support, schedule, interpolated, known):
    """Missing slots hold only an already emitted value. Invalid readings stay masked."""
    time = np.arange(u.shape[1])
    last = np.maximum.accumulate(np.where(valid, time, -1), axis=1)
    prior = np.pad(last[:, :-1], ((0, 0), (1, 0)), constant_values=-1)
    measured = np.where(last >= 0, take(q, last), u[:, :1])
    iq = np.where(last >= 0, take(current, last), 0.)
    dt = np.maximum(1, time-prior)
    vel = np.where(valid & (prior >= 0), 1000*(measured-take(measured, prior))/dt, 0.)
    # For arrival-only models a fixed 2 ms estimate is part of the model, not a device field.
    source = np.where(last >= 0, take(stamp, last), time-2)
    age = .001*(time-source)
    seen = np.where(last >= 0, take(support, last), 1000)
    earliest = np.minimum(seen, np.where(valid & (prior >= 0), take(support, prior), 1000))
    h = np.stack((u, measured, vel, age, ~valid, iq, quantum, np.full_like(u, float(known))), axis=2)
    return View(h, valid, seen, earliest, schedule, interpolated)


def arrival(bare, phase=None):
    """No access to source time, repeated-sample flag or true delay, even during fitting."""
    u, q, current, quantum = bare.transpose(2, 0, 1)
    time = np.broadcast_to(np.arange(u.shape[1]), u.shape)
    expected = time >= 3
    if phase is not None:
        expected = expected & (time % 3 == phase)
    return encode(u, quantum, q, current, expected, time-2, time, expected,
                  np.zeros_like(expected), False)


def stamped(bare, stamps, lag=None):
    """Causal grid at t-lag, using packets available at t or earlier only."""
    u, q, current, quantum = bare.transpose(2, 0, 1)
    time = np.broadcast_to(np.arange(u.shape[1]), u.shape)
    fresh = (time >= 3) & (np.diff(stamps, prepend=-1, axis=1) > 0)
    if lag is None:
        return encode(u, quantum, q, current, fresh, stamps, stamps, fresh,
                      np.zeros_like(fresh), True)
    target = time-lag
    # Ordered latest-value packets. In this 1–3 ms model the left endpoint,
    # when available, must occur in the last three receipt slots.
    prior = [np.maximum(time-j, 0) for j in range(lag)]
    left, right = np.full_like(time, -1), np.full_like(time, -1)
    for ix in prior:
        s = take(stamps, ix)
        left = np.where((ix >= 3) & (s <= target) & (left < 0), ix, left)
        right = np.where((ix >= 3) & (s >= target), ix, right)
    a, b = take(stamps, left), take(stamps, right)
    ok = (left >= 0) & (right >= 0) & (a <= target) & (target <= b)
    frac = (target-a)/np.maximum(1, b-a)
    def read(channel):
        x, y = take(channel, left), take(channel, right)
        return np.where(ok, np.where(target == a, x, np.where(target == b, y, x+(y-x)*frac)), 0.)
    return encode(u, quantum, read(q), read(current), ok, target, a, time >= 6,
                  ok & (a != b), True)


def fifo(u, quantum, packets, lag):
    """Fully delivered stream: packets contain receive/source ticks and two measurements.

    Rows arrive in receive order. A bounded buffer can use an early packet
    at its scheduled source+lag tick. An overdue packet is never backfilled.
    """
    n, ticks = u.shape
    arrival_tick, timestamp, q, current = packets.transpose(2, 0, 1)
    row, event = np.nonzero((arrival_tick >= 0) & (arrival_tick <= timestamp+lag)
                            & (timestamp >= 0) & (timestamp+lag < ticks))
    slot = timestamp[row, event].astype(np.int64)+lag
    time = np.broadcast_to(np.arange(ticks), u.shape)
    a, i, valid = np.zeros_like(u), np.zeros_like(u), np.zeros_like(u, bool)
    a[row, slot], i[row, slot], valid[row, slot] = q[row, event], current[row, event], True
    if valid.sum() != len(slot):
        raise ValueError("unresolved duplicate source stamp in reliable stream")
    return encode(u, quantum, a, i, valid, time-lag, time-lag, time >= lag,
                  np.zeros_like(valid), True)


def transform(name, bare, stamps=None, packets=None):
    if name in UNSTAMPED:
        if stamps is not None or packets is not None:
            raise ValueError("arrival-only receiver forbids device-time inputs")
        return arrival(bare, int(name[-1]) if name.startswith("thin") else None)
    if name in STAMPED and stamps is not None:
        return stamped(bare, stamps, int(name[-1]) if name.startswith("grid") else None)
    if name in BUFFERED and packets is not None:
        return fifo(bare[:, :, 0], bare[:, :, 3], packets, int(name[-1]))
    raise ValueError("missing receiver capability")


def project(view, name, protected=False):
    """Return the disclosed short input and its oldest causal support, per stream.

    The protected diagnostic rebases the first backward difference inside the
    final seven slots. No previous measurement enters that first difference.
    """
    width = 7 if protected else 10
    h = view.tape[:, -width:].copy()
    valid = view.valid[:, -width:]
    scheduled = view.schedule[:, -width:]
    observed = view.observed[:, -width:]
    ready = ((~scheduled | valid).all(1) & valid.any(1))
    if protected:
        times = np.broadcast_to(np.arange(width), valid.shape)
        last = np.maximum.accumulate(np.where(valid, times, -1), axis=1)
        prev = np.pad(last[:, :-1], ((0, 0), (1, 0)), constant_values=-1)
        h[:, :, 2] = np.where(valid & (prev >= 0),
                              1000*(h[:, :, 1]-take(h[:, :, 1], prev))/np.maximum(1, times-prev), 0.)
        # Unscheduled or held slots cannot introduce a value from outside this new window.
        h[:, :, 1:] = np.where(valid[:, :, None], h[:, :, 1:], 0.)
        h[:, :, 4] = ~valid
        support = np.where(valid, observed, 1000).min(1)
    else:
        support = view.support[:, -width:].min(1)
    conservative = support-3 if name in UNSTAMPED else support
    return h, ready, support, conservative
