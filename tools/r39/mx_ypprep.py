"""Fresh confirmation of the original four-command prefixes. All policies are fixed."""
from mx_yiprep import COUNT,STEP,which,work,Task,DIR,dep,result,time,Path,os,sys,np,json,F,TOP,verify
ROOTS=(4490031,4490032,4500031,4500032)
def pieces():return [(r,j)for r in ROOTS for j in range(0,COUNT,4*STEP)]
S=F+("mx_wwbase.py","mx_yiprep.py","mx_ypprep.py","ya_queue.py",DIR/"yigrade/summary/done.json",TOP/"experiments/r39/yp_protocol.md")
def source(r,j,h):
    return dict(np.load(verify(DIR/"ypprep"/which(r,j))/(which(r,h)+".npz")))
def plan():
    q={which(r,j):Task("mx_ypprep.py",(r,j),files=S,gpu=10700)for r,j in pieces()}
    q["summary"]=Task("mx_ypprep.py",("summary",),tuple(q));return q
if __name__=="__main__":
    out=Path(os.environ["MX_OUT"])
    if sys.argv[1]=="summary":
        a=[json.loads((dep(which(r,j))/"result.json").read_text())for r,j in pieces()]
        result(dict(roots=ROOTS,n=sum(t["n"]for t in a),retained=np.sum([t["remaining"]for t in a],0).tolist(),
              peak_mb=max(t["peak_mb"]for t in a),simulated=sum(t["calls"]for t in a)))
    else:work(int(sys.argv[1]),int(sys.argv[2]),out)
