"""First post-pilot development wave. Verification is separate from scientific interpretation."""
from mx_flow import Task
from mx_core import source_files
from mx_roll import TASKS

def plan():
    files=tuple(source_files())+("mx_tasks.py","mx_policy.py")
    jobs={}
    for j in range(64):
        if j<16:
            jobs[f"axis_{j:02}"]=Task("mx_axis.py",(3991300+j,256),files=files)
        for task in TASKS:
            if j>=(16 if task=="pad" else 32):continue
            jobs[f"{task}_{j:02}"]=Task("mx_roll.py",(task,3991211,2*j,2*j+2))
        jobs[f"train_{j:02}"]=Task("mx_roll.py",("train",3991212,8*j,8*j+8))
    raw=tuple(jobs)
    for task in ("axis",*TASKS):
        jobs["stats_"+task]=Task("mx_counts.py",(task,),tuple(k for k in raw if k.startswith(task+"_")))
    jobs["summary"]=Task("mx_roll.py",("summary",),raw)
    return jobs
