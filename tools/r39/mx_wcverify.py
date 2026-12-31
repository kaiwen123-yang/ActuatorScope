"""Repeat the denser and mismatched execution using the four-packet receipts."""
from wc_replay import F,score
from mx_wcstream import close,code,nodes,STEP,POLICIES
from mx_flow import DIR,Task,verify,result
from pathlib import Path
import numpy as np,os,sys
def run(r,j,out):
    p=verify(DIR/"wcfour"/code(r,j))
    d=dict(np.load(p/"fixed.npz"))
    a,gap=score(d,r,j)
    np.savez(out/"acted.npz",**a)
    result(dict(n=STEP,root=r,first=j,gap=gap,clock=len(a["time_ms"]),simulations=int(np.prod(a["y"].shape[:-1])),
                checks=STEP*len(POLICIES)*2,packets=4))
def plan():
    f=F+("mx_wcfour.py",DIR/"wcfour/summary/done.json")
    q={code(r,j):Task("mx_wcverify.py",(r,j),files=f+(DIR/"wcfour"/code(r,j)/"done.json",))for r,j in nodes()}
    q["summary"]=Task("mx_wcverify.py",("summary",),tuple(q))
    return q
if __name__=="__main__":
    out=Path(os.environ["MX_OUT"])
    if sys.argv[1]=="summary":close(out)
    else:run(int(sys.argv[1]),int(sys.argv[2]),out)
