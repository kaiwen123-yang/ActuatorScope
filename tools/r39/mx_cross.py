"""Paired open command / unseen feedback study; predictions must close before scoring."""
from mx_flow import Task,verify_graph,DIR
from mx_core import source_files
from mx_test import MODELS

def schedule_graph(seed,n,block=8):
    verify_graph("learn",True)
    assert n%block==0
    common=tuple(source_files())+tuple(f"mx_{x}.py"for x in
        ("linear","pack","learn","roll","tasks","policy","belief","train","test","fork","choice"))+(
        DIR/"learn/summary/done.json",DIR/"learn/manifest.json")
    jobs={}
    for i in range(0,n,block):
        jobs[f"p{i}"]=Task("mx_fork.py",("prefix",seed,i,i+block),files=common)
    prefix=tuple(jobs)
    predictions=tuple("m_"+m for m in MODELS)
    for m in MODELS:
        jobs["m_"+m]=Task("mx_choice.py",(m,),prefix,gpu=4000)
    for i in range(0,n,block):
        jobs[f"t{i}"]=Task("mx_fork.py",("truth",seed,i,i+block),(f"p{i}",*predictions))
    jobs["summary"]=Task("mx_forkscore.py",(),tuple(jobs))
    return jobs

def plan():return schedule_graph(3992101,128)
