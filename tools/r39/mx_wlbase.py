"""Independent apparatuses. Keep every feasible finite program and its 27 physical costs for robust re-optimization."""
from mx_wfsearch import (params,GRID,PRE,menus,NOMINAL,bank,masks,STEP,CHUNK,Task,DIR,dep,result,verify,FILE,
                    torch,np,Path,os,sys,json,time,export)
from mx_wiguard import mesh
ROOTS=(4270031,4270032)
COUNT=1024
FILES=FILE+("mx_wiguard.py","mx_wlbase.py",DIR/"wigrade/summary/done.json")
def which(r,j):return "a"+str(r)+"_"+str(j)
def blocks():return [(r,j)for r in ROOTS for j in range(0,COUNT,STEP)]
def first(data):
    ids=menus()[0]
    y=bank(data,PRE[ids],GRID,40)[2]
    a=torch.arange(28,device=y.device)
    old=y[:,:28].index_select(2,torch.tensor(NOMINAL,device=y.device))
    C=old.mean(2)[:,a,a%7,0]
    idx=C.argmin(-1);ref=idx%7
    cap=old[:,a,0,a%7,3].amax(-1)
    ok=masks(y,idx,ref,cap)[1]
    f=bank(data,PRE[ids],GRID,80)[2]
    ok&=masks(f,idx,ref,cap)[1]
    rows,p,h=torch.where(ok)
    assert ok[torch.arange(len(idx),device=idx.device),idx,ref].all()
    loss=y[rows,p,:,h,0].contiguous()
    assert loss.shape==(len(rows),27)
    return dict(old=idx.cpu().numpy(),counts=ok.sum((1,2)).cpu().numpy(),
      pre=ids[p.cpu().numpy()],tail=h.cpu().numpy(),cost=loss.cpu().numpy())
def compute(r,j,out):
    start=time.perf_counter()
    data=params(r,COUNT)[j:j+STEP]
    rows=[first(data[x:x+CHUNK])for x in range(0,len(data),CHUNK)]
    z={k:np.concatenate([q[k]for q in rows])for k in rows[0]}
    assert np.isfinite(z["cost"]).all()and z["counts"].sum()==len(z["cost"])
    np.savez(out/"options.npz",**z,settings=data)
    result(dict(root=r,first=j,n=len(data),kept=len(z["cost"]),hypotheses=len(GRID),
          calls=len(data)*len(GRID)*len(menus()[0])*49*2,seconds=time.perf_counter()-start,
          mem=torch.cuda.max_memory_allocated()/1.e6))
def close(out):
    rows=[]
    for r,j in blocks():
        q=json.loads((dep(which(r,j))/"result.json").read_text())
        assert (q["root"],q["first"],q["n"])==(r,j,STEP)
        rows.append(q)
    export(out/"batches.csv",rows)
    result(dict(n=sum(v["n"]for v in rows),kept=sum(v["kept"]for v in rows),
                calls=sum(v["calls"]for v in rows),peak_memory_mb=max(v["mem"]for v in rows)))
def plan():
    jobs={which(r,j):Task("mx_wlbase.py",(r,j),files=FILES,gpu=10500)for r,j in blocks()}
    jobs["summary"]=Task("mx_wlbase.py",("summary",),tuple(jobs))
    return jobs
if __name__=="__main__":
    out=Path(os.environ["MX_OUT"])
    if sys.argv[1]=="summary":close(out)
    else:compute(int(sys.argv[1]),int(sys.argv[2]),out)
