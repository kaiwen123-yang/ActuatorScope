"""New scalar development parents with the same static reference and 1,149 additional checks.
Select the preparation using the prior only. Do not compute any sensor response at this step."""
from mx_wlbase import COUNT,STEP,CHUNK,first,mesh,which,params,PRE,menus,GRID,torch,np,DIR,Task,verify,dep,Path,os,sys,json,result,time,export
from mx_wlvalid import G,evaluate
from mx_wwissue import setup,INDEX
ROOTS=(4310031,4310032)
F=tuple(dict.fromkeys(G+("mx_wwissue.py","mx_wwbase.py","mx_wlvalid.py",DIR/"wwfinal/summary/done.json")))
def blocks():return [(r,j)for r in ROOTS for j in range(0,COUNT,STEP)]
def pieces():return [(r,j)for r in ROOTS for j in range(0,COUNT,STEP*4)]
def single(x,check=False):
    rows=[first(x[j:j+CHUNK])for j in range(0,len(x),CHUNK)]
    q={k:np.concatenate([a[k]for a in rows])for k in rows[0]};q["settings"]=x
    n=len(x);initial=len(q["tail"]);stages=[initial];total=n*len(GRID)*len(menus()[0])*49*2
    for t,w in enumerate(mesh()):
        fail,u=evaluate(q,w,check=check and not t);total+=u
        parent=np.repeat(np.arange(n),q["counts"])
        q["counts"]=np.bincount(parent[~fail],minlength=n)
        for k in ("tail","pre","cost"):q[k]=q[k][~fail]
        assert q["counts"].min()>0 and q["counts"].sum()==len(q["tail"])
        stages.append(len(q["tail"]))
    pre=[];valid=[];blind=[]
    retained=np.repeat(np.arange(n),q["counts"])
    for i in range(n):
        ix=np.flatnonzero(retained==i)
        val=q["cost"][ix].mean(-1);lowest=val.min()
        # Same tie order as WL (first preparation then the stop/brake index).
        z=q["pre"][ix[val==lowest]].min()
        has=q["pre"][ix]==z
        tails=q["tail"][ix][has];fee=val[has]
        l=tails[fee==lowest].min()
        allowed=np.zeros(49,bool);allowed[tails]=True
        pre.append(z);valid.append(allowed);blind.append(l)
        assert allowed[l]
    return dict(params=x,old=q["old"],pre=np.array(pre),valid=np.stack(valid),blind=np.array(blind)),stages,total
def work(r,j,out):
    start=time.perf_counter();setup(64790);z=params(r,COUNT);counts=[];calls=0
    for h in range(j,j+4*STEP,STEP):
        d,v,c=single(z[h:h+STEP],not h)
        counts.append(v);calls+=c
        np.savez(out/(which(r,h)+".npz"),**d)
    result(dict(root=r,first=j,n=4*STEP,remaining=np.sum(counts,0).tolist(),calls=calls,
          seconds=time.perf_counter()-start,peak_mb=torch.cuda.max_memory_allocated()/1.e6))
def plan():
    q={which(r,j):Task("mx_wwbase.py",(r,j),files=F,gpu=9500)for r,j in pieces()}
    q["summary"]=Task("mx_wwbase.py",("summary",),tuple(q))
    return q
if __name__=="__main__":
    out=Path(os.environ["MX_OUT"])
    if sys.argv[1]=="summary":
        a=[json.loads((dep(which(r,j))/"result.json").read_text())for r,j in pieces()]
        result(dict(roots=ROOTS,n=sum(t["n"]for t in a),retained=np.sum([t["remaining"]for t in a],0).tolist(),
              peak_mb=max(t["peak_mb"]for t in a),simulated=sum(t["calls"]for t in a)))
    else:work(int(sys.argv[1]),int(sys.argv[2]),out)
