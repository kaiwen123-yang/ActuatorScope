"""Bind the full-basis constructor in the sensing derivative without altering the failed pilot snapshot."""
from mx_yameter import (FILES,DIR,verify,dep,Task,Path,os,sys,np,load_control,weigh,ensemble,models,source,result,export,
   blocks,key,json,GROUP)
from types import FunctionType
from zk_solve import spline
import mx_yameter,ya_kin,dataclasses
def bound(f,**bindings):return FunctionType(f.__code__,dict(f.__globals__,**bindings),argdefs=f.__defaults__)
sensing=bound(ya_kin.sensing,spline=spline)
panel=bound(mx_yameter.panel,sensing=sensing)
work=bound(mx_yameter.work,panel=panel)
def plan():
    return {k:dataclasses.replace(v,script="mx_yadirect.py",files=v.files+("mx_yameter.py","mx_yatangent.py","zk_solve.py"))
                for k,v in mx_yameter.plan().items()}
if __name__=="__main__":
    out=Path(os.environ["MX_OUT"])
    if sys.argv[1]=="summary":
        rows=[json.loads((dep(key(k,j))/"result.json").read_text())for k,j in blocks()]
        export(out/"checks.csv",rows)
        result(dict(n=sum(z["n"]for z in rows),checks=sum(z["fd"]for z in rows),
           clipped=sum(z["saturated"]for z in rows),**{f:max(z[f]for z in rows)for f in ("grad","kernel","q95","worst")}))
    else:work(sys.argv[1],int(sys.argv[2]),out)
