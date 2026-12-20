"""Synthetic files only. Run python -B -m unittest tools.bench.test_p20_intake."""
from contextlib import redirect_stdout
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from tools.bench import p20_intake as intake


SESSION = dict(intake.META, origin="synthetic", scope="static", outcome="complete",
               device_id="private-device", config_id="private-cfg", board="mock-board",
               firmware="mock-fw", recorder="mock-reader", mode="servo", position_side="rotor")
CAN = dict(SESSION, can_node=7, t_available_basis="host_monotonic_s", rx_clock_id="private-clock",
           t_rx_unit="s")
MANUAL = ",".join(intake.MANUAL) + "\n"
STATIC = MANUAL + "0,23.9,0.2,10,0,NA,22,NA,0\n10,23.9,0.3,10,0,NA,23,NA,0\n"
RX = ",".join(intake.RX) + "\n"
FIRST = "RX,1,DATA,0x2907,8,000affff000c1a00,1,2,0,private-clock\n"
SECOND = FIRST.replace(",1,2,0,", ",1.01,2.01,0,")
EXTRA = "RX,1,DATA,0x2A07,4,00000064,1,2,NA,private-clock\n"


class IntakeTest(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.base = Path(tmp.name).resolve()
        self.enterContext(patch.object(intake, "BASE", self.base))
        self.dir = self.base / "intake"
        self.assertEqual(self.run_cli("init")[0], 0)

    def run_cli(self, *args):
        out = io.StringIO()
        with redirect_stdout(out):
            code = intake.main(args)
        self.assertNotIn("private-", out.getvalue())
        return code, out.getvalue()

    def check(self, meta=SESSION, manual=MANUAL, rx=RX, code=0, save=False):
        for name, data in (("session.json", json.dumps(meta)), ("manual.csv", manual), ("rx.csv", rx)):
            (self.dir / name).write_text(data, encoding="utf-8-sig")
        status, output = self.run_cli("check", *(["--save"] if save else []))
        self.assertEqual(status, code, output)
        return json.loads(output)

    def test_blank_template_never_passes_or_overwrites(self):
        self.assertEqual(self.run_cli("check")[0], 1)
        self.assertEqual(self.run_cli("check", "--save")[0], 2)
        self.assertFalse((self.dir / "archive.json").exists())
        self.check(manual=STATIC)
        self.assertEqual(self.run_cli("init")[0], 2)
        self.assertEqual(self.run_cli("check")[0], 0)
        for name in ("../outside", ".", "A/B", "C:raw", "NUL", "com1"):
            self.assertEqual(self.run_cli("init", name)[0], 2)

    def test_complete_but_empty_or_missing_information(self):
        self.assertIn("no_observations", self.check(code=1)["issues"])
        for m in (dict(origin="unknown"), dict(scope="unknown"), dict(firmware="NA"),
                  dict(position_side="NA"), dict(outcome="unknown")):
            self.check(dict(SESSION, **m), STATIC, code=1)
        self.check(dict(SESSION, outcome="not_run"), STATIC, code=2)
        self.check(dict(SESSION, scope="dynamic"), STATIC, code=2)

    def test_manual_not_iq_or_shaft_reference(self):
        result = self.check(manual=STATIC)
        self.assertEqual(result["origin"], "synthetic")
        self.assertEqual(result["declared_scope"], "static")
        self.assertEqual(result["manual_static"]["span_s"], 10)
        self.assertNotIn("iq_A", result["manual_static"]["ranges"])
        self.assertEqual(result["manual_static"]["ranges"]["bus_A"]["max"], .3)
        for key in ("can_rx", "device_sample_time", "independent_load_angle", "independent_shaft_torque"):
            self.assertIsNone(result[key])

    def test_bad_units_references_blanks_duplicates(self):
        for bad in (STATIC.replace("elapsed_s", "elapsed_ms"), STATIC.replace("iq_A", "tau_shaft_ref"),
                    STATIC.replace("position_deg", "q_load_ref"), STATIC.replace("NA", ""),
                    STATIC.replace("23.9", "NaN"), STATIC.replace("\n10,", "\n0,"),
                    STATIC.replace(",NA,0\n", ",NA,256\n"), STATIC + "0,NA,NA,NA,NA,NA,NA,NA,NA\n",
                    STATIC.replace("motor_degC", "iq_A")):
            with self.subTest(bad=bad):
                self.check(manual=bad, code=2)
        self.check(dict(SESSION, independent_shaft_torque="derived_iq"), STATIC, code=2)
        self.check(dict(SESSION, model="another"), STATIC, code=2)
        self.check(dict(SESSION, firmware=" "), STATIC, code=2)

    def test_faults_aborts_and_missing_samples_are_retained(self):
        self.check(manual=STATIC.replace(",NA,0\n", ",NA,NA\n"), code=1)
        self.check(manual=STATIC.split("\n10,")[0], code=1)
        manual = self.check(manual=STATIC.replace(",NA,0\n", ",NA,17\n"), code=1)
        self.assertEqual(manual["manual_static"]["fault_observations"], 2)
        self.check(dict(SESSION, outcome="aborted"), code=2)
        m = dict(SESSION, outcome="aborted", stop_reason="private-anomaly")
        r = self.check(m, code=1, save=True)
        self.assertEqual((r["outcome"], r["archive"]), ("aborted", "created"))
        self.assertEqual(self.run_cli("check")[0], 1)

    def test_equal_values_are_not_proven_repeats(self):
        result = self.check(CAN, rx=RX+FIRST+SECOND, save=True)
        stats = result["can_rx"]["arrivals"]["position_29"]
        self.assertEqual(stats["frames"], 2)
        self.assertAlmostEqual(stats["arrival_Hz"], 100)
        for k in ("source_repeats", "losses", "p99_adapter_to_host_us"):
            self.assertIsNone(stats[k])
        self.assertEqual(result["can_rx"]["ranges"]["speed_ERPM"]["min"], -10)
        self.assertAlmostEqual(result["can_rx"]["ranges"]["iq_A"]["min"], .12)
        self.assertEqual(self.run_cli("check")[0], 0)

    def test_dynamic_rx_and_independent_frame_kinds(self):
        m = dict(CAN, scope="dynamic", order_2a="big")
        self.check(m, rx=RX+FIRST+SECOND, code=1)
        rx = RX+FIRST+EXTRA+SECOND.replace("000aff", "0014ff")
        dynamic = self.check(m, rx=rx)
        self.assertEqual(dynamic["declared_scope"], "dynamic")
        self.assertEqual(dynamic["can_rx"]["arrivals"]["position_2a"]["frames"], 1)
        self.assertEqual(dynamic["can_rx"]["ranges"]["position_29_deg"]["max"], 2)
        self.assertIsNone(dynamic["independent_shaft_torque"])
        self.check(CAN, rx=rx, code=2)
        self.check(m, rx=RX+EXTRA, code=1)

    def test_rx_rejection_and_clock_consistency(self):
        for change in (dict(mode="MIT"), dict(can_node=8), dict(can_node=True),
                       dict(t_available_basis="wall_clock"), dict(t_rx_unit="ms"),
                       dict(rx_clock_id="NA")):
            self.check(dict(CAN, **change), rx=RX+FIRST+SECOND, code=2)
        for bad in (FIRST, SECOND.replace("2.01", "2"), SECOND.replace("2.01", "1.99"),
                    SECOND.replace("1.01", "1"), SECOND.replace("1.01", "inf"),
                    SECOND.replace("2.01", "nan"), SECOND.replace("private-clock", "other"),
                    SECOND.replace("RX", "TX"), SECOND.replace("DATA", "RTR"),
                    SECOND.replace("2907", "2908"), SECOND.replace("2907", "private-invalid-id"),
                    SECOND.replace("000aff", "ffff")):
            with self.subTest(bad=bad):
                self.check(CAN, rx=RX+FIRST+bad, code=2)
        self.check(CAN, rx=(RX+FIRST+SECOND).replace("t_rx", "t_source"), code=2)

    def test_rx_missing_timestamps_and_overrun(self):
        m = dict(CAN, t_rx_unit="NA", rx_clock_id="NA")
        rx = (FIRST+SECOND).replace(",1,2,", ",NA,2,").replace(",1.01,2.01,", ",NA,2.01,")
        r = self.check(m, rx=RX+rx.replace("private-clock", "NA"))
        self.assertEqual(r["can_rx"]["rx_known"], 0)
        self.check(CAN, rx=RX+FIRST, code=1)
        damaged = SECOND.replace("1a00", "1a03").replace(",0,private-", ",1,private-")
        r = self.check(CAN, rx=RX+FIRST+damaged, code=1)
        self.assertEqual(r["issues"], ["can_fault_reported", "overrun_counter_nonzero"])
        self.check(CAN, rx=RX+FIRST.replace(",0,private-", ",1,private-")+SECOND, code=2)

    def test_archive_detects_changes_in_originals_csv_and_summary(self):
        path = self.dir / "originals" / "private-note.txt"
        path.write_bytes(b"mock")
        r = self.check(manual=STATIC, save=True)
        self.assertEqual(r["original_files"], 1)
        archive = self.dir / "archive.json"
        original = archive.read_bytes()
        self.assertIn("matched", self.run_cli("check", "--save")[1])
        path.write_bytes(b"changed")
        self.assertEqual(self.run_cli("check", "--save")[0], 2)
        self.assertEqual(archive.read_bytes(), original)
        path.write_bytes(b"mock")
        self.check(manual=STATIC.replace("23.9", "24.0"), code=2)
        self.check(manual=STATIC)
        archive.write_bytes(original.replace(b"record_only", b"altered"))
        self.assertEqual(self.run_cli("check")[0], 2)


if __name__ == "__main__":
    unittest.main()
