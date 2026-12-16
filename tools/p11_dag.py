"""Parallel OFFLINE checks for ActuatorScope P11. Lists tasks by default.

No device commands, network access, training or external command file. An
implementation task in the research brief is never marked complete here.
"""
import argparse
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from contextlib import contextmanager
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "local" / "p11"
# name -> (argv after python -B, prerequisite names)
JOBS = {
    "L1-headroom": (["tools/p11_headroom.py"], []),
    "L2-identities": (["tools/p11_fork.py"], []),
    "L3-channels": (["tools/p11_inputs.py", "joint"], []),
    "L4-arm-table": (["tools/p11_inputs.py", "arm"], []),
    "L5-timing": (["tools/p08_timing.py"], []),
    "L6-nad-table": (["tools/p11_inputs.py", "public"], []),
    "L1-shortcut": (["tools/p09_shortcut.py"], []),
    "L1-strata": (["tools/p09_strata.py"], []),
    "L6-coverage": (["tools/p11_coverage.py", "--workers", "3"], ["L2-identities"]),
}


def git(*args):
    return subprocess.check_output(["git", *args], cwd=ROOT)


def fingerprint():
    """Code, tables and configuration, including local modifications to inputs."""
    import numpy
    import scipy
    version = git("rev-parse", "HEAD").decode().strip()
    h = hashlib.sha256(json.dumps([version, JOBS, sys.version, numpy.__version__,
                                    scipy.__version__], sort_keys=True).encode())
    paths = [ROOT / "experiments/phase1/bench_channels.csv"]
    paths.extend((ROOT/"tools").glob("*.py"))
    for prefix in ("p07_", "p08_", "p09_", "p11_"):
        paths.extend((ROOT/"results").glob(prefix+"*.csv"))
    paths.extend((ROOT/"results/p09_external").glob("*.csv"))
    for path in sorted(paths):
        h.update(path.relative_to(ROOT).as_posix().encode()+b"\0")
        h.update(hashlib.sha256(path.read_bytes()).digest())
    return version, h.hexdigest()


def now():
    return datetime.now(timezone.utc).isoformat()


def record(path, obj):
    temp = path.with_name(path.name + ".tmp")
    temp.write_text(json.dumps(obj, indent=2, ensure_ascii=False)+"\n", encoding="utf-8")
    os.replace(temp, path)


@contextmanager
def locked(folder):
    # An OS lock is released on exit. Different run IDs have separate logs.
    folder.mkdir(parents=True, exist_ok=True)
    with (folder / "lock").open("a+b") as f:
        if os.name == "nt":
            import msvcrt
            f.seek(0)
            msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


def execute(folder, name, args, signature):
    env = os.environ.copy()
    env.update(OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1",
               PYTHONUNBUFFERED="1", PYTHONOPTIMIZE="0")
    path = folder / (name+".log")
    state = dict(job=name, started=now(), args=args, fingerprint=signature)
    with path.open("wb") as out:
        try:
            child = subprocess.Popen([sys.executable, "-B", *args], cwd=ROOT,
                                     env=env, stdout=out, stderr=subprocess.STDOUT)
            state.update(pid=child.pid)
            while True:
                record(folder/(name+".heartbeat"), dict(state, updated=now()))
                try:
                    code = child.wait(timeout=10)
                    break
                except subprocess.TimeoutExpired:
                    # Only refresh the heartbeat. Never cancel a job for elapsed time.
                    continue
        except OSError as exc:
            out.write(str(exc).encode())
            code = 1
    return dict(state, exit_code=code, ended=now(),
                log_sha256=hashlib.sha256(path.read_bytes()).hexdigest())


def schedule(folder, version, signature, parallel, resume, jobs, worker=execute):
    status = {}
    (folder/"summary.json").unlink(missing_ok=True)
    waiting = set(jobs)
    live = {}
    record(folder/"manifest.json", dict(sha=version, fingerprint=signature, jobs=jobs,
                                       scope="offline_checks_only", started=now()))
    with ThreadPoolExecutor(max_workers=parallel) as pool:
        while waiting or live:
            progress = False
            for name, (args, deps) in jobs.items():
                if name not in waiting or not all(d in status for d in deps):
                    continue
                if len(live) >= parallel:
                    break
                waiting.remove(name)
                progress = True
                done = folder/(name+".done")
                log = folder/(name+".log")
                cached = {}
                if resume and done.is_file() and log.is_file():
                    try:
                        cached = json.loads(done.read_text(encoding="utf-8"))
                    except ValueError:
                        pass
                if not all(status[d] == "done" for d in deps):
                    status[name] = "skipped"
                    done.unlink(missing_ok=True)
                    (folder/(name+".failed")).unlink(missing_ok=True)
                    record(folder/(name+".skipped"), dict(fingerprint=signature, needs=deps))
                    print("SKIP", name, flush=True)
                    continue
                if (isinstance(cached, dict) and cached.get("fingerprint")==signature
                        and cached.get("job")==name and cached.get("exit_code")==0
                        and cached.get("args")==args
                        and cached.get("log_sha256")==hashlib.sha256(log.read_bytes()).hexdigest()):
                    status[name] = "done"
                    print("REUSE", name, flush=True)
                    continue
                for ext in (".done", ".failed", ".skipped", ".heartbeat"):
                    (folder/(name+ext)).unlink(missing_ok=True)
                live[pool.submit(worker,folder,name,args,signature)] = name
                print("RUN", name, flush=True)
            if live:
                for future in wait(live, return_when=FIRST_COMPLETED).done:
                    name = live.pop(future)
                    try:
                        result = future.result()
                    except Exception as exc:
                        result = dict(job=name, fingerprint=signature, exit_code=1, error=str(exc))
                    status[name] = "done" if result["exit_code"]==0 else "failed"
                    record(folder/(name+"."+status[name]), result)
                    (folder/(name+".heartbeat")).unlink(missing_ok=True)
                    print(status[name].upper(), name, flush=True)
            elif waiting and not progress:
                raise ValueError("cyclic or missing prerequisite: "+str(sorted(waiting)))
    record(folder/"summary.json", dict(sha=version, fingerprint=signature, jobs=status,
                                      scope="offline_checks_only", ended=now()))
    return status


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run-id", help="unique short identifier, omit to list jobs")
    p.add_argument("--jobs", type=int, choices=range(1,7), default=6)
    p.add_argument("--resume", action="store_true", help="reuse matching verified logs")
    a = p.parse_args()
    if not a.run_id:
        print(json.dumps(JOBS, indent=2))
        return
    if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_-]{0,63}", a.run_id):
        p.error("invalid run ID")
    folder = BASE/a.run_id
    with locked(folder):
        if (folder/"manifest.json").exists() and not a.resume:
            p.error("run already exists, add --resume or select another ID")
        v, sig = fingerprint()
        state = schedule(folder, v, sig, a.jobs, a.resume, JOBS)
        if fingerprint() != (v, sig):
            record(folder/"summary.json", dict(invalid="inputs changed during run", jobs=state))
            for name in JOBS:
                (folder/(name+".done")).unlink(missing_ok=True)
            raise SystemExit("Inputs changed. Re-run on a stable checkout.")
        print("Offline checks only:", folder/"summary.json")
        if any(s!="done" for s in state.values()):
            raise SystemExit(1)


if __name__=="__main__":
    main()
