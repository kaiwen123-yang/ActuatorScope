"""Incremental reference receiver, one anonymous stream and one host tick per call.

No I/O. The vectorized P14I benchmarks are timed separately. Pass only
already received feedback; duplicate and late records cannot rewrite an output.
"""
from collections import deque
from math import isfinite
from numbers import Integral

from p14_clock_views import METHODS, BUFFERED, UNSTAMPED


class Receiver:
    def __init__(self, mode, quantum):
        if mode not in METHODS or not isfinite(quantum) or quantum <= 0:
            raise ValueError("receiver configuration")
        self.mode = mode
        self.quantum = quantum
        self.tick = 0
        self.last = None
        self.first_command = None
        self.recent = deque(maxlen=3)
        self.pending = {}
        self.late = 0

    def step(self, sent, feedback=None, stamp=None, packets=()):
        """Emit one immutable eight-field model input at the current millisecond.

        feedback=(q in rad, current in A) is a latest-value record. stamp is
        a verified source tick, forbidden for the arrival/phase-only modes.
        For fifo modes provide packets=[(source_tick, q, current), ...] only.
        """
        t = self.tick
        if not isfinite(sent):
            raise ValueError("missing command")
        if self.first_command is None:
            self.first_command = sent
        value = None
        if self.mode in BUFFERED:
            if feedback is not None or stamp is not None:
                raise ValueError("FIFO requires packet events")
            lag = int(self.mode[-1])
            for s, q, i in packets:
                if not isinstance(s, Integral) or not 1 <= t-s <= 3 or not isfinite(q+i):
                    raise ValueError("unverified FIFO time or value")
                if s+lag < t:
                    self.late += 1
                elif s+lag in self.pending:
                    raise ValueError("repeated source stamp")
                else:
                    self.pending[s+lag] = (s, q, i)
            value = self.pending.pop(t, None)
        else:
            if packets:
                raise ValueError("unexpected extra sample stream")
            if self.mode in UNSTAMPED and stamp is not None:
                raise ValueError("no source clock")
            if t >= 3:
                if feedback is None or not all(isfinite(a) for a in feedback):
                    raise ValueError("latest-value record required")
                q, i = feedback
                if self.mode in UNSTAMPED:
                    if self.mode == "arrival" or t % 3 == int(self.mode[-1]):
                        value = (t-2, q, i)
                else:
                    if not isinstance(stamp, Integral) or not 1 <= t-stamp <= 3:
                        raise ValueError("stamp outside registered bounds")
                    if self.recent and (stamp < self.recent[-1][0] or
                                        (stamp == self.recent[-1][0] and
                                         (q, i) != self.recent[-1][1:])):
                        raise ValueError("source reset or conflicting duplicate")
                    changed = not self.recent or stamp != self.recent[-1][0]
                    self.recent.append((stamp, q, i))
                    if self.mode == "timestamp":
                        if changed:
                            value = (stamp, q, i)
                    else:
                        s = t-int(self.mode[-1])
                        left = next((v for v in reversed(self.recent) if v[0] <= s), None)
                        right = next((v for v in self.recent if v[0] >= s), None)
                        if left and right:
                            if left[0] == right[0]:
                                value = left
                            else:
                                w = (s-left[0])/(right[0]-left[0])
                                value = (s, left[1]+w*(right[1]-left[1]), left[2]+w*(right[2]-left[2]))
        velocity = 0.
        if value is not None:
            if self.last:
                velocity = 1000*(value[1]-self.last[2])/(t-self.last[0])
            self.last = (t, *value)
        if self.last is None:
            source, q, current = t-2, self.first_command, 0.
        else:
            _, source, q, current = self.last
        self.tick += 1
        return (sent, q, velocity, .001*(t-source), float(value is None), current,
                self.quantum, float(self.mode not in UNSTAMPED))
