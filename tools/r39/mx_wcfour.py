"""Retrieve only frozen four-packet candidates. No re-selection of a control rule."""
from wc_replay import F,select
from mx_wcstream import nodes,code
from mx_flow import Task,result,dep
from pathlib import Path
import json,numpy as np,os,sys
def work(r,j,out):
    d,q=select(r,j)
    np.savez(out/"fixed.npz",**d);result(q)
def close():
    rows=[json.loads((dep(code(r,j))/"result.json").read_text())for r,j in nodes()]
    assert sum(v["mismatch"]for v in rows)==336
    assert all((v["packets"],v["noise"])==(4,1)for v in rows)
    result(dict(n=sum(v["n"]for v in rows),replaced=sum(v["mismatch"]for v in rows),
           checks=sum(v["tests"]for v in rows),maxerr=max(v["gap"]for v in rows),
           replay_only=sum(v["branches"]for v in rows),packets=4,noise=1))
def plan():
    q={code(r,j):Task("mx_wcfour.py",(r,j),files=F,gpu=3300)for r,j in nodes()}
    q["summary"]=Task("mx_wcfour.py",("summary",),tuple(q))
    return q
if __name__=="__main__":
    if sys.argv[1]=="summary":close()
    else:work(int(sys.argv[1]),int(sys.argv[2]),Path(os.environ["MX_OUT"]))
