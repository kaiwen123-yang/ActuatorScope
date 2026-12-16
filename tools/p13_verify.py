"""Run the complete public P13 numerical checks without caches, devices or training."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
import os
from pathlib import Path
import subprocess
import sys
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
CHECKS=(
    "tools/p13_contact_check.py", "tools/p13_contact_menu_check.py",
    "-m unittest tools.risk13.test tools.risk13d.test tools.risk13f.test",
    "-m tools.risk13.score","-m tools.risk13.diagnostic","-m tools.risk13d.score",
    "-m tools.risk13f.score","-m tools.risk13f.precision results/p13_net_stats.npz",
    "tools/deploy/p13_score.py","tools/deploy/p13_queue_score.py",
    "tools/deploy/p13_reserve_replay.py","tools/deploy/p13_menu_score.py",
    "tools/p13_net_score.py","tools/p13_net_score.py --posterior",
    "tools/p13_net_score.py --mismatch","tools/p13_net_score.py --secant",
    "tools/p13_locked_score.py","tools/p13_roll_score.py","tools/p13_paced_score.py",
    "tools/p13_switch_score.py","tools/p13_viewer.py --check")


def rows(part):
    with (ROOT/"results"/("p13_"+part+".csv")).open(encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def duty():
    for fold in ("pilot","dev","repeat"):
        key="duty_"+fold
        parents=rows(key+"_parents")
        all_rows=rows(key)
        assert len(all_rows)==120
        for row in all_rows:
            val=lambda k:float(row[k])
            checks=[val("max_share")<=.5,val("H")>=10*val("MDD"),val("margin")>=0,
                    val("conflicts")>=.1*val("matched") if val("matched") else None]
            flags=["pass" if x else "NA" if x is None else "fail" for x in checks]
            assert [row["A"+str(i)] for i in range(1,5)]==flags
            assert row["joint"]==("fail" if "fail" in flags else "NA" if "NA" in flags else "pass")
            if row["law"]!="all":
                continue
            part=[r for r in parents if all(r[k]==row[k] for k in ("mode","task","rule"))]
            assert len(part)==val("parents")==len({r["parent"] for r in part})
            for k in ("matched","conflicts"):
                assert sum(int(r[k]) for r in part)==val(k)
            assert sum(int(r["matched"])>0 for r in part)==val("matching_parents")
            mean=lambda k:np.mean([float(r[k]) for r in part])
            h=min(mean("j"+str(j)) for j in range(7))
            assert abs(h-val("H"))<1.e-7
            for k in ("GN4","G1","cold"):
                assert abs(mean(k)-val(k))<1.e-7
            assert abs(mean("G1")-mean("GN4")-.2*h-val("margin"))<1.e-7
        print("PASS",key,len(all_rows),"rules and",len(parents),"parent records",flush=True)


def run(cmd):
    env=dict(os.environ,OPENBLAS_NUM_THREADS="1",MKL_NUM_THREADS="1",OMP_NUM_THREADS="1",
             PYTHONDONTWRITEBYTECODE="1",CUDA_VISIBLE_DEVICES="")
    p=subprocess.run([sys.executable,"-B",*cmd.split()],cwd=ROOT,env=env,capture_output=True,text=True)
    if p.returncode:
        raise RuntimeError(cmd+"\n"+p.stdout+p.stderr)
    print("PASS",cmd,flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--jobs",type=int,default=3,choices=range(1,7))
    args=parser.parse_args()
    if not __debug__:
        raise SystemExit("assertions must be enabled")
    duty()
    with ThreadPoolExecutor(args.jobs) as executor:
        list(executor.map(run,CHECKS))
    print("PASS P13 public checks",len(CHECKS),"+ duty")
