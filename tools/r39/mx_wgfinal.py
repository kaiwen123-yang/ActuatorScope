"""Restore the omitted root names for the paired bootstrap. No change to a plan or to a measured value."""
from pathlib import Path
import os,dataclasses
import mx_wgsummary as table
from mx_wgtrial import ROOTS
table.ROOTS=ROOTS
def plan():
    v=table.plan()["final"]
    return {"final":dataclasses.replace(v,script="mx_wgfinal.py",files=(*v.files,"mx_wgsummary.py"))}
if __name__=="__main__":table.report(Path(os.environ["MX_OUT"]))
