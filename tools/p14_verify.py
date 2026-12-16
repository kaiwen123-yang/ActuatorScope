"""Recheck all P14 public scores on a clean checkout with NumPy and Python."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from p13_verify import run

CHECKS=(
    "tools/p14_clock_test.py","tools/p14_clock_check.py",
    "tools/deploy/p14_cause_score.py","-m unittest tools.risk14.test","-m tools.risk14.score",
    "tools/p14_label_score.py","tools/p14_score.py approx","tools/p14_score.py exact",
    "tools/p14_refit_score.py","tools/p14_runtime_score.py","tools/p14_onecore_score.py",
    "tools/p14_window_score.py","tools/p14_cache_score.py","tools/p14_viewer.py --check")


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("--jobs",type=int,default=3,choices=range(1,7))
    a=cli.parse_args()
    if not __debug__:
        raise SystemExit("enable assertions")
    with ThreadPoolExecutor(a.jobs) as pool:
        list(pool.map(run,CHECKS))
    print("PASS",len(CHECKS),"P14 public commands. Native risk test requires g++.")
