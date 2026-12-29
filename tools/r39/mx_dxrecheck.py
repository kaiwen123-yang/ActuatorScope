"""Exercise the clean assembly path on all signed training outputs without retraining."""
from mx_dxnewfit import plan as rerun

def plan():
    return rerun(replay=True)
