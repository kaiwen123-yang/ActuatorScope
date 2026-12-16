"""Observe the fixed offline comparison, verify job artifacts and run dependent scoring."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from p11_dag import now, record, locked
from p11_family import digest, ROOT, WORK
from p11_train import RUN, SEEDS, fingerprint
from p11_batch import ORDER


def compute(steps, sig, wait):
    output = RUN / f"audit_{steps}"
    output.mkdir(exist_ok=True,parents=True)
    with locked(output):
        keys = [f"{model}_{seed}_{steps}" for model in ORDER for seed in SEEDS]
        verified = {}
        while True:
            pending, unavailable = [],[]
            progress = 0
            for k in keys:
                folder = RUN/k
                done = folder/"train.done"
                if k in verified:
                    progress += steps
                    continue
                if done.exists():
                    item = json.loads(done.read_text())
                    assert item["job_id"]==k and item["exit_code"]==0 and item["inputs_sha"]==sig
                    assert item["status"]=="done" and item["step"]==steps
                    assert all(digest(folder/f)==h for f,h in item["outputs"].items())
                    verified[k] = digest(done)
                    progress += steps
                    continue
                beat = folder/"heartbeat.json"
                if beat.exists():
                    live = json.loads(beat.read_text())
                    assert live["inputs_sha"]==sig
                    progress += live["step"]
                pending.append(k)
                if list(folder.glob("failed_*.json")) or list(folder.glob("error_*.json")):
                    unavailable.append(k)
            state = dict(inputs_sha=sig,stage=steps,checked=len(verified),total=len(keys),
                         steps=progress,budget=steps*len(keys),pending=pending,previous_errors=unavailable,
                         updated=now(),hardware_feedback=False)
            record(output/"heartbeat.json",state)
            print(now(),steps,len(verified),"/",len(keys),progress,"steps",unavailable,flush=True)
            if not pending:
                break
            if not wait:
                return False
            time.sleep(15)
        done = output/"score.done"
        code = digest(ROOT/"tools/p11_decide.py")
        if done.exists():
            cached = json.loads(done.read_text())
            if cached["prerequisites"]==verified and cached["code"]==code and cached["exit_code"]==0:
                if all(digest(ROOT/"results"/f)==h for f,h in cached["outputs"].items()):
                    print("verified previous scores")
                    return True
            raise ValueError("scoring inputs or outputs changed; preserve previous run")
        for phase in ("freeze","score"):
            cmd = [sys.executable,"-Bu","tools/p11_decide.py",phase,"--steps",str(steps)]
            rc = subprocess.run(cmd,cwd=ROOT).returncode
            if rc:
                record(output/f"{phase}_{time.time_ns()}.failed",dict(exit_code=rc,cmd=cmd))
                raise SystemExit(rc)
        tables = list((ROOT/"results").glob(f"p11_train{steps}_*.csv"))
        assert len(tables)==7 and all(p.stat().st_size>100 for p in tables)
        record(done,dict(prerequisites=verified,exit_code=0,code=code,
                         outputs={p.name:digest(p) for p in tables},ended=now()))
        return True


if __name__=="__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--wait",action="store_true")
    p.add_argument("--stage",type=int,choices=(2500,20000),required=True)
    args = p.parse_args()
    print("ready",compute(args.stage,fingerprint(),args.wait))
