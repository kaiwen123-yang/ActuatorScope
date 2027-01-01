"""Same clock, same schedules. Use an independent high-level process and cache reference geometry."""
import mx_vgclock as base
from vk_worker import Planner,ThreadPoolExecutor,verify_case,bound
from mx_flow import Task,TOP,DIR
from pathlib import Path
import os
def executor(n):return Planner()if n==1 else ThreadPoolExecutor(n)
def plan():
    old=base.plan()["clock"]
    return {"clock":Task("mx_vkclock.py",files=old.files+("mx_vgclock.py","vk_worker.py",
         TOP/"experiments/r39/vk_clock.md",DIR/"vgclock/clock/done.json"),cpu=22)}
if __name__=="__main__":
    runner=bound(base.run,ThreadPoolExecutor=executor,verify_case=verify_case)
    runner(Path(os.environ["MX_OUT"]))
