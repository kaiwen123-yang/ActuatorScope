"""Offline checks for the references and the boundary labels."""
import unittest
import struct
import numpy as np

from tools.bench.p23_signal import position, unwrap_step, DURATION, BINS
from tools.bench.p23_audit import crossings, frequency_rows, phase_witness, chirp_rows
from tools.bench.p23_integral import integrated


class Signals(unittest.TestCase):
    def test_bounds(self):
        for mode, seconds in DURATION.items():
            q = np.array([position(mode, i/1000) for i in range(int(1000*seconds)+1)])
            self.assertTrue(np.isfinite(q).all() and q.min() >= 29.5 and q.max() <= 34.81)
            self.assertLess(np.abs(np.diff(q)).max()*1000, 3)
            self.assertLess(np.abs(np.diff(q, 2)).max()*1000000, 17)
            self.assertAlmostEqual(q[-1], 31.5)

    def test_unwrap(self):
        for a, b, step, wrap in [(3599, 0, 1, 1), (0, 3598, -2, -1), (1799,-1800,1,1),
                                 (-1800,1799,-1,-1),(3600,3601,1,0),(7200,7200,0,0)]:
            self.assertEqual(unwrap_step(a,b), (step,wrap))
        for a, b in [(7215,3615), (1100,0), (100,109), (3590,20), (7200,0)]:
            with self.assertRaises(ValueError):
                unwrap_step(a,b)

    def test_crossings_not_wraps(self):
        for values, sign in [([359.9,360.,360.,360.1],1), ([360.1,360.,360.,359.9],-1)]:
            rows=[dict(phase="target_request",direction=sign)]
            for i, q in enumerate(values):
                rows.append(dict(phase="pre" if not i else "response",unwrapped_deg=q,raw_deg=q,
                                 repetition=1, from_tx_s=i*.02, speed_erpm=sign*70,
                                 stamp_ns=i*20000000,wrap_sign=0,line=i))
            result=crossings(rows)
            self.assertEqual(len(result),1)
            self.assertEqual(result[0]["threshold_deg"],360)
            self.assertEqual(result[0]["wrap_sign"],0)

    def test_joint_fit(self):
        rows=[]
        for t in np.arange(12,32,.02):
            signal=position("multisine", t)
            rows.append(dict(phase="response", from_tx_s=t, target_deg=signal,
                             raw_deg=31.5+.75*(signal-31.5), speed_erpm=0, iq_A=0, repetition=1))
        tones=frequency_rows(rows)
        self.assertEqual(len(tones), len(BINS))
        np.testing.assert_allclose([r["gain"] for r in tones],.75,atol=1e-9)
        with self.assertRaises(ValueError):
            frequency_rows(rows[100:])

    def test_time_bracket_and_corrupt_target(self):
        ev = [("pre", 0, "")]
        for k in range(190):
            dt = max(0, ev[-1][1]-1_000_000)
            target = round(position("align", dt/1e9)*10000)
            data = bytes(8)+struct.pack(">i",target)
            ev.append(("target_request", k*20000000+3000000, data.hex()))
            ev.append(("response", (k+1)*20000000, ""))
        self.assertLess(abs(phase_witness(ev,"align")-2000000), 2000)
        ev[201] = ("target_request", ev[201][1], bytes(12).hex())
        with self.assertRaises(ValueError):
            phase_witness(ev,"align")

    def test_chirp_windows(self):
        rev = [dict(repetition=1, phase="response", from_tx_s=t, target_deg=position("chirp",t),
                    raw_deg=position("chirp",t)) for t in np.arange(2,52,.02)]
        result = chirp_rows(rev)
        self.assertEqual(len(result),10)
        np.testing.assert_allclose([r["relative_amplitude"] for r in result],1.,atol=1e-8)
        with self.assertRaises(ValueError):
            chirp_rows(rev[:500]+rev[600:])

    def test_velocity_units(self):
        t = np.array([0, 500000000, 1000000000])
        for sign in (-1,1):
            self.assertAlmostEqual(integrated(t, np.ones(3)*70*sign),5*sign)
