"""Audit P15 published simulation tables without access to private weights or devices."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import json
from p13_verify import run
from p15_tables import OUT,hash_file

CHECKS=("tools/p15_manifest.py",*(f"tools/p15_score.py {p}" for p in ("pilot","dev","repeat","shift")),
        "tools/p15_roll_score.py","tools/p15_mechanism_score.py","tools/p15_three_score.py",
        "tools/p15_paths.py","tools/p15_oracle.py","tools/p15_clock_score.py",
        "tools/p15_exposure_score.py","tools/p15_final_score.py","tools/p15_replica_score.py",
        "tools/p15_viewer.py --check")


def check_sources():
    root=OUT.parent/"tools"
    locks=[json.loads((OUT/name).read_text()) for name in (
           "p15_model_receipt.json","p15_depth_receipt.json")]
    for lock in locks:
        for key,signature in lock["source"].items():
            p=root/key
            if key in ("p15_world.py","p15_coupled.py"):
                p=root/"fork"/key
            assert hash_file(p)==signature,(key,signature)
    for name in ("p15_three_receipt.json","p15_ode_receipt.json","p15_feedback_receipt.json"):
        assert (OUT/name).is_file()
    assert hash_file(root/"p15_three.py")==json.loads((OUT/"p15_three_receipt.json").read_text())["config"]["sha"]
    a,b=locks
    assert len(a["models"])==132 and len(b["models"])==len(b["coupled"])==18
    primary=sum(m["config"]["steps"]-(1024 if label.startswith(("tuned_","long_")) else 0)
                for label,m in a["models"].items())
    total=primary+sum(m["config"]["steps"]-2048 for m in b["models"].values())+sum(
                       m["config"]["steps"] for m in b["coupled"].values())
    assert primary==153600 and total==282624
    print("PASS source fingerprints, 168 terminal results,",total,"nonduplicated optimizer updates")


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("--jobs",type=int,choices=range(1,7),default=3)
    args=cli.parse_args()
    if not __debug__:
        raise SystemExit("enable assertions")
    check_sources()
    with ThreadPoolExecutor(args.jobs) as executor:
        list(executor.map(run,CHECKS))
    print("PASS",len(CHECKS),"P15 public checks")
