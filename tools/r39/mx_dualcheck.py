"""Clean graph for the 0.18 and 0.32 feedback experiment. Use in place of the historical feedback graph."""
from mx_flow import Task
from mx_feedback import plan as legacy

def plan():
    jobs=legacy()
    jobs["summary"]=Task("mx_rescore.py",("score",),deps=jobs["summary"].deps,files=("mx_feedback.py",))
    return jobs
