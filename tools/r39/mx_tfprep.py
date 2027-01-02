from mx_uaprep import (COUNT,STEP,which,work,Task,DIR,dep,result,Path,os,sys,np,json,S,TOP,verify)
ROOTS=(4810031,4810032)
def pieces():return [(r,j)for r in ROOTS for j in range(0,COUNT,4*STEP)]
SOURCE=S+("mx_tfprep.py","mx_uaprep.py","mx_wwbase.py","zk_pool.py","qx_queue.py","mx_tmux.sh",
          DIR/"teexact/summary/done.json",TOP/"experiments/r39/tf_design.md")
def source(r,j,h):
    with np.load(verify(DIR/"tfprep"/which(r,j))/(which(r,h)+".npz"))as f:return dict(f)
def plan():
    q={which(r,j):Task("mx_tfprep.py",(r,j),files=SOURCE,gpu=10900)for r,j in pieces()}
    q["summary"]=Task("mx_tfprep.py",("summary",),tuple(q));return q
if __name__=="__main__":
    out=Path(os.environ["MX_OUT"])
    if sys.argv[1]=="summary":
        a=[json.loads((dep(which(r,j))/"result.json").read_text())for r,j in pieces()]
        result(dict(roots=ROOTS,n=sum(t["n"]for t in a),retained=np.sum([t["remaining"]for t in a],0).tolist(),
                    peak_mb=max(t["peak_mb"]for t in a),simulated=sum(t["calls"]for t in a)))
    else:work(int(sys.argv[1]),int(sys.argv[2]),out)
