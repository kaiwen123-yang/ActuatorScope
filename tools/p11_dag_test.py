"""No subprocesses or hardware. Test offline marker and failure handling."""
import contextlib
import hashlib
import io
import tempfile
import unittest
from pathlib import Path
from p11_dag import schedule


class OfflineSchedule(unittest.TestCase):
    def test_isolation_and_resume(self):
        jobs = {"a": (["a"], []), "b": (["b"], ["a"]), "c": (["c"], [])}
        seen = []
        fail = {"a"}

        def run(folder, name, args, signature):
            seen.append(name)
            data = name.encode()
            (folder/(name+".log")).write_bytes(data)
            return dict(job=name, args=args, fingerprint=signature, exit_code=int(name in fail),
                        log_sha256=hashlib.sha256(data).hexdigest())

        with tempfile.TemporaryDirectory() as path, contextlib.redirect_stdout(io.StringIO()):
            root = Path(path)
            def call(sig="x"):
                seen.clear()
                return schedule(root, "test", sig, 2, True, jobs, run)
            self.assertEqual(call(), {"a":"failed", "b":"skipped", "c":"done"})
            self.assertCountEqual(seen, ["a", "c"])
            fail.clear()
            self.assertEqual(set(call().values()), {"done"})
            self.assertCountEqual(seen, ["a", "b"])
            self.assertFalse(list(root.glob("*.skipped")))
            self.assertFalse(list(root.glob("*.failed")))
            call()
            self.assertEqual(seen, [])
            (root/"a.log").write_bytes(b"modified")
            call()
            self.assertEqual(seen, ["a"])
            call("new")
            self.assertCountEqual(seen, ["a", "b", "c"])
            jobs["a"] = (["a"], ["b"])
            with self.assertRaises(ValueError):
                call("other")


if __name__ == "__main__":
    unittest.main()
