"""Assemble disjoint simulation training and study banks after a complete MX2 wave."""
from mx_core import source_files
from mx_flow import Task,DIR,verify_graph

def plan():
    verify_graph("wave",True)
    files=tuple(source_files())+("mx_linear.py","mx_roll.py","mx_policy.py","mx_tasks.py",
        DIR/"wave/manifest.json",DIR/"wave/summary/done.json")
    jobs={"check":Task("mx_pack.py",("check",),files=files)}
    for i in range(32):
        jobs[f"fit_{i:02}"]=Task("mx_pack.py",("fit",i*16,i*16+16),("check",))
        if i<16:jobs[f"study_{i:02}"]=Task("mx_pack.py",("study",i*4,i*4+4),("check",))
    jobs["summary"]=Task("mx_pack.py",("summary",),tuple(jobs)[1:])
    return jobs
