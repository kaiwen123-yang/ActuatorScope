"""Move selected private files between independent ActuatorScope checkouts."""
import argparse
import hashlib
import os
from pathlib import Path
import shutil
import stat
import subprocess
import sys
import tempfile


ROOT = Path(__file__).resolve().parents[1]
ORIGIN = "https://github.com/kaiwen123-yang/ActuatorScope.git"
P22 = "data/raw/AK60/2026-12-20/P22/bench/AK60_20261220_three_runs.zip"
P23 = "data/raw/AK60/2026-12-20/P23/AK60_P23_20261220.zip"
REQUIRED = {
    P22: "c4491d7d65b8ec6c55881f14ab6f3bc4be1dd6cf2d23c7a0c06e87ee369a5698",
    P23: "ec9fbcd1b30cc7f3555f76288b35b88eeab841f2fc2f424838e135c21550ef2a",
    "data/raw/public/DaRUS-5015/v1/identification_theta_dot=1p5708.csv":
        "d8627372598e7002f15703e1befe1f08f53cc1a697d25e2ea3899fadbff6eb7a",
    "data/raw/public/DaRUS-5015/v1/README.md":
        "efabd7a6559f9dbbf143cc46746a02e956f40d33ef98299626056140c43457c0",
}


def require_files(root, checksums=REQUIRED):
    check_paths(root, checksums)
    for key, expected in checksums.items():
        if sha256(root / key) != expected:
            raise ValueError(f"SHA-256 mismatch: {key}")


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def validate_key(key):
    parts = key.split("/")
    if (not key.startswith(("data/raw/", "checkpoints/"))
            or any(not p or p.startswith(".") or p.endswith((".", " "))
                   or any(c in p for c in '\\:*?<>|"\n\r\0') for p in parts)
            or Path(key).suffix.lower() in {".pem", ".key", ".pfx"}):
        raise ValueError(f"unsafe private path: {key!r}")


def check_paths(root, keys):
    for key in keys:
        validate_key(key)
        p = root
        for part in key.split("/"):
            p = p / part
            try:
                reject_link(p)
            except FileNotFoundError:
                break
    raw = b"".join(k.encode("utf8") + b"\0" for k in keys)
    result = subprocess.run(["git", "-C", root, "check-ignore", "-z", "--stdin"],
                            input=raw, stdout=subprocess.PIPE)
    if result.returncode != 0 or result.stdout != raw:
        raise ValueError(f"private paths must be ignored and untracked in {root}")


def return_keys(root):
    """Only traverse the portable checkout. Never inventory the archive's other data."""
    todo = [root / "data" / "raw", root / "checkpoints"]
    if (root / "data").exists():
        reject_link(root / "data")
    while todo:
        p = todo.pop()
        if not os.path.lexists(p):
            continue
        reject_link(p)
        if p.is_dir():
            todo.extend(p.iterdir())
        else:
            yield p.relative_to(root).as_posix()


def reject_link(path):
    st = path.lstat()
    if stat.S_ISLNK(st.st_mode) or getattr(st, "st_file_attributes", 0) & 1024:
        raise ValueError(f"linked path: {path}")


def transfer(source, target, keys):
    """Copy missing files, never replace an existing file."""
    keys = sorted(set(keys))
    if not keys:
        return 0
    for root in (source, target):
        check_paths(root, keys)
    plan = []
    for key in keys:
        src, dst = source / key, target / key
        digest = sha256(src)
        if key in REQUIRED and digest != REQUIRED[key]:
            raise ValueError(f"invalid source checksum: {key}")
        if dst.exists():
            if sha256(dst) != digest:
                raise FileExistsError(f"conflict, keep both versions: {key}")
        else:
            plan.append((src, dst, digest))
    for src, dst, digest in plan:
        dst.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=dst.parent, prefix=".transfer-") as folder:
            temp = Path(folder) / "copy.part"
            with src.open("rb") as inp, temp.open("xb") as out:
                shutil.copyfileobj(inp, out, 1024 * 1024)
                out.flush()
                os.fsync(out.fileno())
            if sha256(temp) != digest or sha256(src) != digest:
                raise ValueError(f"source changed or copy failed: {src.name}")
            if os.name == "nt":
                temp.rename(dst)  # Windows refuses an existing target.
            else:
                os.link(temp, dst)
            if sha256(dst) != digest:
                raise ValueError(f"target changed after copy: {dst}")
    return len(plan)


def git(root, *args):
    return subprocess.check_output(
        ["git", "--no-optional-locks", "-C", root, "-c", "core.quotepath=false", *args],
        encoding="utf8", errors="replace", timeout=90,
        env={**os.environ, "GIT_TERMINAL_PROMPT": "0"}).strip()


def fast_forward(root, revision):
    if git(root, "branch", "--show-current") != "main":
        raise ValueError(f"switch to main explicitly before updating {root}")
    if git(root, "rev-parse", "HEAD") == revision:
        return
    if git(root, "status", "--porcelain", "--untracked-files=no"):
        raise ValueError(f"commit tracked edits first: {root}")
    if git(root, "merge-base", "HEAD", revision) != git(root, "rev-parse", "HEAD"):
        raise ValueError(f"local commits, inspect history before syncing {root}")
    git(root, "merge", "--ff-only", "--no-overwrite-ignore", revision)
    if git(root, "rev-parse", "HEAD") != revision:
        raise ValueError(f"HEAD changed during sync: {root}")


def replay(root):
    """Run the three existing offline CLIs on decoded tables from the pinned archives."""
    from zipfile import ZipFile

    require_files(root)
    local = root / "local"
    local.mkdir(exist_ok=True)
    reject_link(local)
    with tempfile.TemporaryDirectory(dir=local, prefix="replay-") as workspace:
        work = Path(workspace)
        p22 = ["audit.json", "pilot/audit.json", "pilot/events.csv"]
        p22 += [f"round_{i}/{name}.csv" for i in (1, 2, 3)
                for name in ("events", "trials", "legs")]
        p23 = [f"p23-{k}-A/verified/{name}" for k in ("band", "turn")
               for name in ("audit.json", "events.csv")]
        for archive, selected in [(P22, p22), (P23, p23)]:
            with ZipFile(root / archive) as z:
                for path in selected:
                    z.extract(path, work)
        band = work / "p23-band-A/verified"
        turn = work / "p23-turn-A/verified"
        out = work / "tables"
        for cmd in (("p24_repeats", work, work / "pilot", out),
                    ("p24_wave", band, out / "p24_wave.csv"),
                    ("p24_local_velocity", band, turn, out / "p24_velocity.csv")):
            subprocess.run([sys.executable, "-B", "-m", "tools.bench." + cmd[0], *cmd[1:]],
                           cwd=root, check=True, env={**os.environ, "PYTHONOPTIMIZE": ""})
        for name in ("bench", "contrasts", "interpolation", "integral", "wave", "velocity"):
            file = f"p24_{name}.csv"
            data = (out / file).read_bytes()
            if data != (root / "results" / file).read_bytes():
                raise ValueError(f"replay differs: {file}")
            print("PASS", file, len(data.splitlines()) - 1, "rows, byte-identical")


def check_repo(root):
    reject_link(root)
    meta = root / ".git"
    reject_link(meta)
    if (not meta.is_dir() or (meta / "objects/info/alternates").exists()
            or Path(git(root, "rev-parse", "--show-toplevel")) != root
            or Path(git(root, "rev-parse", "--absolute-git-dir")) != meta
            or Path(git(root, "rev-parse", "--path-format=absolute", "--git-common-dir")) != meta
            or git(root, "rev-parse", "--is-shallow-repository") != "false"
            or git(root, "remote", "get-url", "origin") != ORIGIN
            or git(root, "remote", "get-url", "--push", "origin") != ORIGIN):
        raise ValueError(f"expected independent ActuatorScope clone: {root}")


def describe(root):
    check_repo(root)
    print(root, git(root, "log", "-1", "--oneline"))
    print(git(root, "status", "--short", "--branch", "--untracked-files=all"))
    logs = sorted((root / "logs/daily").glob("????-??-??.md"))
    if logs:
        tail = logs[-1].read_text(encoding="utf8").splitlines()
        print(logs[-1].name, next((x for x in reversed(tail) if x.startswith("## ")), ""))
    require_files(root)
    print("PASS", len(REQUIRED), "offline inputs (SHA-256)")


def update(target, source=None):
    git(target, "fetch", "--no-tags", "origin", "refs/heads/main")
    tip = git(target, "rev-parse", "FETCH_HEAD")
    if source and (git(source, "branch", "--show-current") != "main"
                   or git(source, "rev-parse", "HEAD") != tip):
        raise ValueError("source is not at GitHub main, inspect local commits and sync first")
    fast_forward(target, tip)
    print("GitHub main", tip)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", nargs="?", default="status",
                        choices=["status", "update", "depart", "return", "verify"])
    parser.add_argument("--portable", type=Path, default=Path("G:/ActuatorScope"))
    parser.add_argument("--archive", type=Path, default=Path("H:/ActuatorScope"))
    parser.add_argument("--include", action="append", default=[],
                        help="depart: extra ignored file relative to project root, use /")
    parser.add_argument("--offline", action="store_true", help="depart/return: no network, require matching code")
    args = parser.parse_args()
    g, h = args.portable.absolute(), args.archive.absolute()
    if args.include and args.action != "depart":
        parser.error("--include is for depart only")
    if args.offline and args.action == "update":
        parser.error("update needs GitHub")
    if args.action == "verify":
        check_repo(ROOT)
        replay(ROOT)
        return
    if args.action == "status":
        print("Local view only. GitHub has not been contacted.")
        describe(ROOT)
        for root in (g, h):
            if root != ROOT:
                if (root / ".git").is_dir():
                    describe(root)
                else:
                    print(root, "not connected or no standalone checkout")
        return
    if args.action == "update":
        check_repo(ROOT)
        update(ROOT)
        describe(ROOT)
        return
    if ROOT not in (g, h) or g == h:
        parser.error("choose the two distinct checkouts, including this one")
    for root in (g, h):
        check_repo(root)
    leaving = args.action == "depart"
    source, target = (h, g) if leaving else (g, h)
    if leaving:
        files = [*REQUIRED, *args.include]
    else:
        files = list(return_keys(g))
    count = transfer(source, target, files)
    print(f"Private files {source} -> {target}: {count} new, {len(set(files))} checked")
    if not args.offline:
        update(target, source)
    for root in (g, h):
        describe(root)
    if (git(g, "rev-parse", "HEAD") != git(h, "rev-parse", "HEAD")
            or any(git(p, "branch", "--show-current") != "main" for p in (g, h))):
        raise ValueError("private transfer complete, main commits do not match")
    if any(git(p, "status", "--porcelain", "-uno") for p in (g, h)):
        raise ValueError("tracked edits are not synchronized, review git status")
    print("Matching main commits. Untracked work listed above stays local.")


if __name__ == "__main__":
    if not sys.stdout.isatty():
        sys.stdout.reconfigure(encoding="utf-8")
    try:
        main()
    except (ValueError, OSError, subprocess.SubprocessError) as exc:
        sys.exit(f"STOP: {exc}")
