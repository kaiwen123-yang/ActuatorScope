"""Check an optimistic local actuator envelope with a dual feasibility correction and physical units."""
from mx_ylbank import (POP,asset,read,TOP,DIR,Task,result,dep,np,Path,json,sys,os,verify,export)
from mx_yaports import key
from yc_solve import T
from scipy.optimize import linprog,OptimizeWarning
from functools import lru_cache
import warnings
SOURCE=("mx_yxauthority.py","mx_ylbank.py","mx_yaports.py","yc_solve.py","zs_basis.py","qx_stats.py",
        DIR/"ylgrade/summary/done.json",DIR/"yaports/summary/done.json",TOP/"experiments/r39/yx_bound.md")
SCALE=.00080
STAGES=("slide","task","rms","complete")
def scope(G,step):
    assert G.shape[-2:]==(30,48)
    rows=list(range((0,6,18,30)[step]))
    if step:rows.remove(1)
    b=np.full(len(rows),.0001)
    if step:b[0]=0.
    data=[];rhs=[]
    data.append(np.pad(np.vstack((T,-T)),((0,0),(0,1))))
    rhs.append(np.ones(2*len(T)))
    for g in G:
        top=np.column_stack((1000.*SCALE*g[[1]],np.ones(1)))
        data.append(top);rhs.append(np.zeros(1))
        if step:
            data.append(np.pad(1000.*SCALE*g[rows],((0,0),(0,1))))
            rhs.append(b)
    raw=np.concatenate(data);bound=np.concatenate(rhs)
    s=np.max(abs(raw),axis=1);p=s>0.
    return raw,bound,raw[p]/s[p,None],bound[p]/s[p]
@lru_cache(None)
def left():
    a=np.linalg.pinv(T)
    assert abs(a@T-np.eye(48)).max()<1.e-10
    return a
def solve(G,step):
    raw,limit,A,b=scope(G,step)
    obj=np.r_[np.zeros(48),-1.]
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore",category=OptimizeWarning,message="Unrecognized options detected.*")
        a=linprog(obj,A_ub=A,b_ub=b,bounds=(None,None),method="highs",options=dict(threads=1,
            primal_feasibility_tolerance=1.e-9,dual_feasibility_tolerance=1.e-9))
    if not a.success:raise ArithmeticError(a.message)
    v=a.x;dual=np.maximum(-a.ineqlin.marginals,0.)
    h=float(A[:,-1]@dual);assert h>1.e-10
    dual/=h
    w=A[:,:48].T@dual
    extra=float(abs(w@left()).sum());up=float(dual@b)+extra
    amplitude=float(abs(T@v[:-1]).max())
    residual=float((raw@v-limit).max())
    val=float(v[-1])
    assert abs(val-up)<5.e-5 and amplitude<1.000005 and residual<1.e-5 and val>=-1.e-5,(val,up,residual)
    return dict(achieved=val,upper=up,between=abs(val-up),dual=extra,raw_error=max(0.,residual),max_mrad=amplitude*SCALE*1000.)
def cases(name,r,i,h,G,clips):
    rows=[];best=1.e10
    for j,k in enumerate(STAGES):
        a=solve(G,j)
        assert a["upper"]<=best+5.e-5
        best=a["upper"]
        rows.append(dict(model=name,root=r,parent=i,history=h,worlds=len(G),limit=k,clipped=clips,**a))
    return rows
def sources(k,j):
    if k=="empirical":return tuple(DIR/"yaports"/key("dev",i)/"done.json"for i in range(j,j+24,4))
    return tuple(asset(r,i)for r,i in POP[j:j+24])
def work(k,j,out):
    rows=[]
    if k=="empirical":
        for i in range(j,j+24,4):
            with np.load(verify(DIR/"yaports"/key("dev",i))/"response.npz")as f:
                g=f["G"];m=f["clips"]
            for h in range(4):
                for a in range(2):
                    for t,name in enumerate(("measured03","measured30")):
                        rows.extend(cases(name,4130013,i+h,a,g[h,a,:,t],int(m[h,a,:,t].sum())))
    else:
        for r,i in POP[j:j+24]:
            d=read(r,i);P=d["DG"]
            for h in range(3):
                for name,g in (("nominal",P[h,:1]),("physical",P[h]),("learned",d["joint_G"][h,None].astype(float)),
                    ("ensemble",np.concatenate((P[h],d["D"][h])))):
                    rows.extend(cases(name,r,i,h,g,0))
    export(out/"history.csv",rows)
    result(dict(source=k,start=j,n=24,programs=len(rows),gap=max(q["between"]for q in rows)))
def jobs():return [(k,j)for k,n in (("empirical",96),("forecast",288))for j in range(0,n,24)]
def label(k,j):return k+str(j)
def report(out):
    import csv
    from collections import defaultdict
    rows=[];details=[];raw=[]
    for k,j in jobs():
        with (dep(label(k,j))/"history.csv").open()as f:raw.extend(csv.DictReader(f))
    a=defaultdict(list)
    for r in raw:a[r["model"],r["limit"],int(r["root"]),int(r["parent"])].append(r)
    for (name,c,r,i),q in a.items():
        assert len(q)==(2 if name.startswith("measured")else 3)
        vals=[float(z["upper"])for z in q]
        details.append(dict(method=name,stage=c,root=r,parent=i,min_mN=min(vals),average_mN=np.mean(vals),
                  any_mN=max(vals),clips=sum(int(z["clipped"])for z in q),gap=max(float(z["between"])for z in q)))
    for k in sorted(set(z["method"]for z in details)):
        for c in STAGES:
            values=[v for v in details if v["method"]==k and v["stage"]==c]
            for name,ids in (("all",values),("novel",[v for v in values if v["parent"]%4>=2]),
                ("known",[v for v in values if v["parent"]%4<2]),("no_clips",[v for v in values if not v["clips"]])):
                q=np.array([z["min_mN"]for z in ids])
                rows.append(dict(method=k,stage=c,group=name,n=len(q),median=np.median(q),mean=q.mean(),p90=np.quantile(q,.90),
                     above=int((q>10.+5.e-5).sum()),below=int((q<10.-5.e-5).sum()),close=int((abs(q-10.)<=5.e-5).sum())))
    export(out/"parents.csv",details);export(out/"bounds.csv",rows)
    result(dict(rows=len(details),programs=len(raw),gap=max(float(r["between"])for r in raw),
       margin=max(float(r["dual"])for r in raw),residual=max(float(r["raw_error"])for r in raw)))
def plan():
    q={label(k,j):Task("mx_yxauthority.py",(k,j),files=SOURCE+sources(k,j))for k,j in jobs()}
    q["summary"]=Task("mx_yxauthority.py",("summary",),tuple(q));return q
if __name__=="__main__":
    out=Path(os.environ["MX_OUT"])
    if sys.argv[1]=="summary":report(out)
    else:work(sys.argv[1],int(sys.argv[2]),out)
