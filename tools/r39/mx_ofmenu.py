"""Freeze the paired C alternatives before any independent scorer is run."""
from of_menu import *
def cid(r,i):return f"p{r}_{i}"
def jobs_c():return [(r,i)for i in range(72)for r in CPARENTS]
def compute(r,i,out):
    d=design_c(r,i);assert all(np.isfinite(z).all()for z in d.values())
    save(out/"legal.npz",**d)
    result(dict(r=r,i=i,active=int((d["gain"]>0).sum()),gap=d["error"].max(0).tolist()))
def close_c(out):
    rows=[];time_rows=[];err=[]
    for r in CPARENTS:
        v=[]
        for i in range(72):
            with np.load(dep(cid(r,i))/"legal.npz")as z:v.append({k:z[k]for k in ("hyp","early","size","error","times","gain")})
        d=pack(v);err.append(d["error"].max((0,1)))
        for j,k in enumerate(OPTIONS):
            g=d["gain"][:,:,j];amp=d["size"][:,:,j]
            rows.append(dict(root=r,option=k,n=len(d["gain"]),active=int((g>0.).all(1).sum()),any_active=int((g>0.).any(1).sum()),
                large=int((g>.01).all(1).sum()),maximin=g.min(1).max(),mean=g.mean(),pose=amp[...,0].max(),
                path=amp[...,1].max(),feedback=amp[...,2].max(),changed=int((d["hyp"]!=d["early"]).any(1).sum())))
        for j,k in enumerate(("prefix","dynamics","solve","features")):
            a=1000.*d["times"][...,j]
            time_rows.append(dict(root=r,stage=k,n=a.size,median=np.median(a),p95=np.quantile(a,.95),maximum=a.max()))
    export(out/"menu.csv",rows);export(out/"timing.csv",time_rows)
    result(dict(roots=CPARENTS,keys=OPTIONS,counts=len(jobs_c()),max_geometry_error=np.max(err,0).tolist(),eligible=DEPLOY))
def plan():
    jobs={cid(r,i):Task("mx_ofmenu.py",(r,i),files=CINPUT)for r,i in jobs_c()}
    jobs["summary"]=Task("mx_ofmenu.py",("summary",),tuple(jobs))
    return jobs
if __name__=="__main__":
    out=Path(os.environ["MX_OUT"])
    if sys.argv[1]=="summary":close_c(out)
    else:compute(int(sys.argv[1]),int(sys.argv[2]),out)
