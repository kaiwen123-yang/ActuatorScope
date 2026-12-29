"""Recover the 44 already signed feedback nodes. Actual commands must follow their own branch."""
from mx_flow import Task
from mx_rescore import plan as recovery

def plan():
    old=recovery()["summary"]
    return {"summary":Task("mx_rescore.py",("recover",),files=old.files+("mx_feedback.py","mx_choice.py"))}
