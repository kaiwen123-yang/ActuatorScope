"""New single-drive systems. No measurements are read when committing the first four commands."""
from mx_wwbase import COUNT,STEP,which,work,Task,DIR,dep,result,time,Path,os,sys,np,json,F
from mx_flow import TOP,verify
ROOTS=(4440031,4440032)
def pieces():return [(r,j)for r in ROOTS for j in range(0,COUNT,4*STEP)]
S=F+("mx_wwbase.py","mx_yiprep.py","ya_queue.py",DIR/"yegrade/summary/done.json",DIR/"ws7net/summary/done.json",TOP/"experiments/r39/yi_protocol.md")
def plan():
    q={which(r,j):Task("mx_yiprep.py",(r,j),files=S,gpu=10400)for r,j in pieces()}
    q["summary"]=Task("mx_yiprep.py",("summary",),tuple(q))
    return q
if __name__=="__main__":
    out=Path(os.environ["MX_OUT"])
    if sys.argv[1]=="summary":
        a=[json.loads((dep(which(r,j))/"result.json").read_text())for r,j in pieces()]
        result(dict(roots=ROOTS,n=sum(t["n"]for t in a),retained=np.sum([t["remaining"]for t in a],0).tolist(),
              peak_mb=max(t["peak_mb"]for t in a),simulated=sum(t["calls"]for t in a)))
    else:work(int(sys.argv[1]),int(sys.argv[2]),out)
