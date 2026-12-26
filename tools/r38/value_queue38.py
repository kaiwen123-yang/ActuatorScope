"""One low-priority active-information worker, gated on verified training. No new control rounds."""
import fcntl
import sys
import subprocess as sp
import time
from pathlib import Path
from core38 import D, SEEDS, SRC, read, write, sha, signed
from queue38 import available, receipt, hashout
from value38 import OUT, tags, table, GROUPS, check, input_file
from model38 import METHODS


def run():
    lock = (OUT/"session.lock").open("a")
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    signature = signed(SRC/"active38.py",SRC/"planner38.py")
    remaining = tags()
    failed = []
    while remaining:
        ram,gpu,disk = available()
        choices = []
        for key in remaining[:]:
            name,seed = key
            p = OUT/f"{name}_{seed}.json"
            if p.exists():
                old = read(p)
                assert old["code"]==signature and all(old["files"][g]==sha(OUT/f"{g}_{name}_{seed}.npz") and
                        old["inputs"][g]==sha(input_file(g)) for g in GROUPS)
                remaining.remove(key)
                continue
            if name in METHODS:
                status = receipt(f"train_{seed}_{METHODS.index(name)}_{name}")
                r = read(status)if status.is_file()else {}
                if r.get("status")!="ok":
                    if r.get("status")in ("error","blocked") or (D/"state/train2.rc").is_file():
                        failed.append(key)
                        remaining.remove(key)
                    continue
            choices.append(key)
        if not remaining:
            break
        if not choices or min(ram,gpu)<14500 or disk<45000:
            time.sleep(10.)
            continue
        name,seed = choices[0]
        if name in METHODS:
            r = read(receipt(f"train_{seed}_{METHODS.index(name)}_{name}"))
            assert hashout(r["job"])==r["out"]
        fn = OUT/f"{name}_{seed}.{time.time_ns()}.log"
        print("begin",name,seed,len(remaining),flush=True)
        with fn.open("xb") as f:
            r = sp.run(["nice","-n","17",sys.executable,"-Bu",str(SRC/"active38.py"),name,str(seed)],
                       stdout=f,stderr=sp.STDOUT)
        if r.returncode:
            print("error",fn.name,flush=True)
            remaining.remove((name,seed))
            failed.append((name,seed))
        else:
            assert (OUT/f"{name}_{seed}.json").is_file()
    if failed:
        raise RuntimeError(str(failed))
    table()


if __name__=="__main__":
    run()
