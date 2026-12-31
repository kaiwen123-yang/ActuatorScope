"""Prepare independent single-actuator development groups. Same early selection and all prior hard checks."""
from mx_wwbase import COUNT,STEP,which,work,Task,DIR,dep,result,time,Path,os,sys,np,json,F
ROOTS=(4340031,4340032)
def pieces():return [(r,j)for r in ROOTS for j in range(0,COUNT,STEP*4)]
S=F+("mx_wwbase.py","mx_ws7prep.py",DIR/"wwcross/summary/done.json",DIR.parents[1]/"work/experiments/r39/ws7_protocol.md")
def plan():
    q={which(r,j):Task("mx_ws7prep.py",(r,j),files=S,gpu=9800)for r,j in pieces()}
    q["summary"]=Task("mx_ws7prep.py",("summary",),tuple(q))
    return q
if __name__=="__main__":
    out=Path(os.environ["MX_OUT"])
    if sys.argv[1]=="summary":
        a=[json.loads((dep(which(r,j))/"result.json").read_text())for r,j in pieces()]
        result(dict(roots=ROOTS,n=sum(t["n"]for t in a),retained=np.sum([t["remaining"]for t in a],0).tolist(),
              peak_mb=max(t["peak_mb"]for t in a),simulated=sum(t["calls"]for t in a)))
    else:work(int(sys.argv[1]),int(sys.argv[2]),out)
