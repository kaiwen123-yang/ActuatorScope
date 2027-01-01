"""Same trial as UT. Overlap the native feedback rollout with both physical state preparations."""
import mx_utclock as old
from ux_workers import Broker,bound
from mx_flow import Task,TOP,DIR
from pathlib import Path
import os
def plan():
    f=old.plan()["clock"].files+("mx_utclock.py","ux_workers.py","mx_uxclock.py",DIR/"uwclock/clock/done.json",TOP/"experiments/r39/ux_test.md")
    return {"clock":Task("mx_uxclock.py",files=f,cpu=16)}
if __name__=="__main__":bound(old.run,make=Broker)(Path(os.environ["MX_OUT"]))
