"""Tests with synthetic data only, never remote GitHub or machine captures."""
import os
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch

from tools import portable


class Transfer(unittest.TestCase):
    def setUp(self):
        local = Path(__file__).resolve().parents[1] / "local"
        local.mkdir(exist_ok=True)
        work = tempfile.TemporaryDirectory(dir=local)
        self.addCleanup(work.cleanup)
        self.a, self.b = (Path(work.name) / k for k in ("archive", "portable"))
        # exFAT has no file ownership. Trust only the two test repos for this test process.
        env = {"GIT_CONFIG_COUNT": "2", "GIT_CONFIG_KEY_0": "safe.directory",
               "GIT_CONFIG_VALUE_0": self.a.as_posix(), "GIT_CONFIG_KEY_1": "safe.directory",
               "GIT_CONFIG_VALUE_1": self.b.as_posix()}
        context = patch.dict(os.environ, env)
        context.start()
        self.addCleanup(context.stop)
        for folder in (self.a, self.b):
            subprocess.run(["git", "init", "-q", "-b", "main", folder], check=True)
            (folder / ".gitignore").write_text("/data/raw/\n/checkpoints/\n")
        self.key = "data/raw/fixture/run.bin"
        (self.a / self.key).parent.mkdir(parents=True)
        (self.a / self.key).write_bytes(b"fixture one")

    def test_copy_and_repeat(self):
        self.assertEqual(portable.transfer(self.a, self.b, [self.key]), 1)
        self.assertEqual((self.b / self.key).read_bytes(), b"fixture one")
        self.assertEqual(portable.transfer(self.a, self.b, [self.key]), 0)

    def test_conflict_stops_whole_batch_before_any_writes(self):
        other = "checkpoints/model.pt"
        for root, val in ((self.a, b"new"), (self.b, b"old")):
            (root / "checkpoints").mkdir()
            (root / other).write_bytes(val)
        with self.assertRaises(FileExistsError):
            portable.transfer(self.a, self.b, [self.key, other])
        self.assertFalse((self.b / self.key).exists())
        self.assertEqual((self.b / other).read_bytes(), b"old")

    def test_missing_or_damaged_required_input(self):
        with self.assertRaises(FileNotFoundError):
            portable.require_files(self.b, {self.key: "bad"})
        with self.assertRaises(ValueError):
            portable.require_files(self.a, {self.key: "bad"})

    def test_return_includes_new_measurements_and_weights_only(self):
        for key in ("checkpoints/v1/model.bin", "local/tmp.bin", "tools/a.py"):
            (self.a / key).parent.mkdir(parents=True)
            (self.a / key).write_bytes(b"x")
        files = portable.return_keys(self.a)
        self.assertEqual(sorted(files), ["checkpoints/v1/model.bin", self.key])

    def test_fast_forward_rejects_dirty_or_divergent_history(self):
        def run(*args):
            return subprocess.check_output(["git", "-C", self.a, "-c", "user.name=Test",
                "-c", "user.email=test@example.invalid", "-c", "commit.gpgsign=false", *args],
                text=True).strip()

        run("add", ".gitignore")
        run("commit", "-qm", "base")
        run("switch", "-qc", "upstream")
        run("commit", "--allow-empty", "-qm", "one")
        newer = run("rev-parse", "HEAD")
        run("switch", "-q", "main")
        (self.a / ".gitignore").write_text("changed\n")
        with self.assertRaises(ValueError):
            portable.fast_forward(self.a, newer)
        self.assertEqual((self.a / ".gitignore").read_text(), "changed\n")
        (self.a / ".gitignore").write_text("/data/raw/\n/checkpoints/\n")
        portable.fast_forward(self.a, newer)
        self.assertEqual(run("rev-parse", "HEAD"), newer)
        run("commit", "--allow-empty", "-qm", "mine")
        mine = run("rev-parse", "HEAD")
        run("switch", "-q", "upstream")
        run("commit", "--allow-empty", "-qm", "theirs")
        theirs = run("rev-parse", "HEAD")
        run("switch", "-q", "main")
        with self.assertRaises(ValueError):
            portable.fast_forward(self.a, theirs)
        self.assertEqual(run("rev-parse", "HEAD"), mine)

    def test_only_untracked_private_paths_allowed(self):
        for key in ("README.md", "data/raw/../../README.md", "checkpoints/../token",
                    "data/raw/.env", "checkpoints/file:stream", "C:/Windows/a",
                    "../data/raw/a", r"data\raw\..\..\outside"):
            with self.subTest(key=key), self.assertRaises(ValueError):
                portable.transfer(self.a, self.b, [key])
        (self.b / ".gitignore").write_text("")
        with self.assertRaises(ValueError):
            portable.transfer(self.a, self.b, [self.key])
        self.assertFalse((self.b / self.key).exists())
