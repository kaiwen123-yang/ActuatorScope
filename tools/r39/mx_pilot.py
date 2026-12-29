"""Run six parallel pilot directions. Entire graph must pass before scaling comparisons."""
from mx_flow import Task
from mx_core import source_files
from mx_roll import TASKS

def plan():
    files=tuple(source_files())+("mx_tasks.py","mx_policy.py")
    jobs={"axis_0":Task("mx_axis.py",(3991110,128),files=files)}
    for task in (*TASKS,"train"):
        jobs[task+"_0"]=Task("mx_roll.py",(task,3991112 if task=="train" else 3991111,0,2))
    jobs["summary"]=Task("mx_roll.py",("summary",),tuple(jobs))
    return jobs
