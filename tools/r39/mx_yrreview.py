"""No recipe changes. Read the corrected controls for the previous panel only."""
from mx_yrfixed import bound,names,KEYS
import yr_score as core
import numpy as np
from pathlib import Path
import os
def verify(path):
    if path.parent.name=="yrprior":path=path.parent.parent/"yrfixed"/path.name
    return core.verify(path)
def plan():
    f=[]
    for item in core.input_files(KEYS):
        p=Path(item)
        if p.parent.parent.name=="yrprior":item=core.DIR/"yrfixed"/p.parent.name/p.name
        f.append(item)
    return {"summary":core.Task("mx_yrreview.py",files=(*f,"mx_yrfixed.py","mx_yadirect.py"))}
if __name__=="__main__":
    evaluate=bound(core.evaluate,dimension=names,verify=verify)
    bound(core.report,evaluate=evaluate)(KEYS)
