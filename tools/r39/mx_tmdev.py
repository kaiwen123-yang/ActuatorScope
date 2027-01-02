"""Execute the signed policies and the remaining candidates as a separate diagnostic upper set."""
from mx_tmvalue import (SOURCE,DIR,TASKS,POL,Task,verify,dep,result,export,Path,os,sys,json,np,digest)
from mx_tmfork import run,name,groups,receipt,F
def locks():
    p=verify(DIR/"tmvalue/early")/"policy.npz"
    q=verify(DIR/"tmvalue/summary")
    assert json.loads((q/"result.json").read_text())["first"]==digest(p)
    return q
SOURCE_DEV=tuple(dict.fromkeys(SOURCE+F+("mx_tmvalue.py","mx_tmfork.py","mx_tmdev.py",DIR/"tmvalue/early/done.json",
                                        DIR/"tmvalue/summary/done.json")))
def plan():
    d={name(r,j):Task("mx_tmdev.py",(r,j),files=SOURCE_DEV+(receipt(r,j),))for r,j in groups("dev")}
    d["summary"]=Task("mx_tmdev.py",("summary",),tuple(d));return d
def grade(out):
    meta=[json.loads((dep(name(r,j))/"result.json").read_text())for r,j in groups("dev")]
    export(out/"checks.csv",meta)
    result(dict(n=sum(t["n"]for t in meta),calls=sum(t["calls"]for t in meta),
           saturated=sum(v["saturated"]for v in meta),outside=sum(v["outside"]for v in meta),
           error=max(t["controls_gap"]for t in meta),prefix=max(t["history_gap"]for t in meta)))
if __name__=="__main__":
    out=Path(os.environ["MX_OUT"]);locks()
    if sys.argv[1]=="summary":grade(out)
    else:run("dev",*map(int,sys.argv[1:]),out)
