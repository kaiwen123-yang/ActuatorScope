"""AS-P14I receiver permissions and causality on anonymous synthetic event fixtures. NumPy only."""
import unittest

import numpy as np
import p14_clock_views as views
from p14_clock_stream import Receiver


def fixture(n=5):
    t = np.arange(240)
    rng = np.random.default_rng(14081)
    delay = rng.integers(1, 4, size=(n, 240))
    source = np.maximum.accumulate(t-delay, axis=1)
    source[:, :3] = -1
    bare = np.stack((np.cos(t/28)+np.zeros_like(source), .005*source, -.025*source,
                     np.full(source.shape, .0001)), -1)
    stamps = np.broadcast_to(t, source.shape)
    packets = np.stack((stamps+delay, stamps, .005*stamps, -.025*stamps), -1)
    order = np.argsort(packets[:, :, 0], axis=1, kind="stable")
    packets = packets[np.arange(n)[:, None], order]
    packets[packets[:, :, 0] >= 240] = -1
    return bare, source, packets


def dispatch(name, bare, stamps, packets):
    if name in views.UNSTAMPED:
        return views.transform(name, bare)
    if name in views.STAMPED:
        return views.transform(name, bare, stamps=stamps)
    return views.transform(name, bare, packets=packets)


class ClockTests(unittest.TestCase):
    def setUp(self):
        self.bare, self.source, self.packets = fixture()

    def test_only_disclosed_fields(self):
        for method in views.UNSTAMPED:
            with self.assertRaises(ValueError):
                views.transform(method, self.bare, stamps=self.source)
            row = views.transform(method, self.bare)
            self.assertFalse(row.tape[:, :, 7].any())
            np.testing.assert_allclose(row.tape[:, :, 3][row.valid], .002, atol=0, rtol=0)
        for method in views.STAMPED+views.BUFFERED:
            with self.assertRaises(ValueError):
                views.transform(method, self.bare)

    def test_all_prefixes(self):
        for method in views.METHODS:
            full = dispatch(method, self.bare, self.source, self.packets)
            for end in range(1, 241):
                seen = self.packets.copy()
                seen[seen[:, :, 0] >= end] = -1
                short = dispatch(method, self.bare[:, :end], self.source[:, :end], seen)
                for part, arr in zip(short, full):
                    self.assertTrue(np.array_equal(part, arr[:, :end]), (method, end))

    def test_fresh_thinning(self):
        for phase in range(3):
            view = views.arrival(self.bare, phase)
            for t, mask in zip(self.source, view.valid):
                self.assertTrue((np.diff(t[mask]) > 0).all())
                self.assertTrue((np.where(mask)[0] % 3 == phase).all())

    def test_constant_velocity_grid(self):
        for lag in (1, 2, 3):
            for mode in ("grid", "fifo"):
                view = dispatch(mode+str(lag), self.bare, self.source, self.packets)
                target = np.broadcast_to(np.arange(240)-lag, view.valid.shape)
                ok = view.valid
                np.testing.assert_allclose(view.tape[:, :, 1][ok], target[ok]*.005, atol=1e-14)
                np.testing.assert_allclose(view.tape[:, :, 5][ok], -target[ok]*.025, atol=1e-14)
                np.testing.assert_allclose(view.tape[:, :, 3][ok], lag*.001, atol=1e-14)
                if lag == 3:
                    self.assertTrue(ok[:, 6:].all())
                    np.testing.assert_allclose(view.tape[:, 7:, 2], 5., atol=1e-10)

    def test_incremental_and_vectorized(self):
        # Nonlinear waveforms on irregular timestamps and packets with ties in arrival time.
        bare = self.bare.copy()
        bare[:, :, 1] = np.sin(self.source*.039)
        bare[:, :, 2] = np.cos(self.source*.017)
        for name in views.METHODS:
            full = dispatch(name, bare, self.source, self.packets)
            for j, stream in enumerate(bare):
                receiver = Receiver(name, .0001)
                out = []
                for t, (u, q, i, _) in enumerate(stream):
                    if name in views.BUFFERED:
                        batch = [(int(row[1]), row[2], row[3]) for row in
                                 self.packets[j, self.packets[j, :, 0] == t]]
                        out.append(receiver.step(u, packets=batch))
                    else:
                        stamp = int(self.source[j, t]) if name in views.STAMPED and t >= 3 else None
                        out.append(receiver.step(u, (q, i) if t >= 3 else None, stamp))
                np.testing.assert_allclose(out, full.tape[j], atol=1e-12, rtol=0, err_msg=name)
                self.assertLessEqual(len(receiver.pending), 2)

    def test_incremental_contract(self):
        with self.assertRaises(ValueError):
            Receiver("arrival", .001).step(0., (0., 0.), 0)
        fifo = Receiver("fifo3", .001)
        with self.assertRaises(ValueError):
            fifo.step(0., packets=[(1, .2, 0.)])
        fifo = Receiver("fifo1", .001)
        fifo.step(0.)
        fifo.step(0.)
        self.assertEqual(fifo.step(0., packets=[(0, .2, 1.)])[4], 1.)
        self.assertEqual(fifo.late, 1)

    def test_late_packet_never_retrofitted(self):
        packets = self.packets.copy()
        late = packets[:, :, 0] > packets[:, :, 1]+1
        self.assertTrue(late.any())
        changed = packets.copy()
        changed[late, 2:] = np.nan
        a = dispatch("fifo1", self.bare, None, packets)
        b = dispatch("fifo1", self.bare, None, changed)
        np.testing.assert_array_equal(a.tape, b.tape)
        self.assertTrue(np.isfinite(b.tape).all())

    def test_duplicate_and_reordering(self):
        a = dispatch("fifo3", self.bare, None, self.packets)
        b = dispatch("fifo3", self.bare, None, self.packets[:, ::-1])
        np.testing.assert_array_equal(a.tape, b.tape)
        repeated = np.concatenate((self.packets, self.packets[:, :1]), axis=1)
        with self.assertRaises(ValueError):
            dispatch("fifo3", self.bare, None, repeated)

    def test_protected_window(self):
        # Replace values with source time <228 (arrival <231 if no stamps).
        # The seven-slot projection cannot expose a previous reading as a velocity predecessor.
        for name in views.METHODS:
            old = dispatch(name, self.bare, self.source, self.packets)
            bare, packets = self.bare.copy(), self.packets.copy()
            bare[:, :228, 0] += 20.
            if name in views.UNSTAMPED:
                bare[:, :231, 1:3] += 10.
            else:
                bare[self.source < 228, 1:3] += 10.
                packets[packets[:, :, 1] < 228, 2:] += 10.
            new = dispatch(name, bare, self.source, packets)
            x, ready, _, earlier = views.project(old, name, True)
            y = views.project(new, name, True)[0]
            np.testing.assert_array_equal(x, y)
            self.assertTrue((earlier[ready] >= 228).all())


if __name__ == "__main__":
    unittest.main()
