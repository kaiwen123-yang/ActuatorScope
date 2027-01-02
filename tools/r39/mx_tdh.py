"""Numerical audit only. Reintegrate each already issued wire and its own baseline without reopening the decisions."""
from mx_tdgplan import (F,POP,DIR,TOP,Task,tag,verify,dep,result,export,Path,np,os,sys,json,NAMES,SPEC,plant)
from tn_arm import replay
from tm_program import masks
BLOCK=6
FROZEN=F+("mx_tdgplan.py","mx_tdgscore.py","mx_tdh.py",TOP/"experiments/r39/tdh_check.md",
         DIR/"tdgscore/summary/done.json")
def plan():
    q={}
    for r,i in POP[::BLOCK]:
        src=tuple(DIR/k/tag(r,j)/"done.json"for k in ("tdgplan","tdgscore")for j in range(i,i+BLOCK))
        q[tag(r,i)]=Task("mx_tdh.py",(r,i),files=FROZEN+src)
    q["summary"]=Task("mx_tdh.py",("summary",),tuple(q))
    return q
def assess(r,i,check=False):
    with np.load(verify(DIR/"tdgplan"/tag(r,i))/"plans.npz")as f:d={k:f[k]for k in ("base","wire","observed")}
    with np.load(verify(DIR/"tdgscore"/tag(r,i))/"actual.npz")as f:native=f["y"]
    combined=[];calls=0;gap=0.;repeats=0
    for l,(h,rep,sub)in enumerate(SPEC):
        b=d["base"][l]
        proposal=np.concatenate((b[None]*0.,d["wire"][l]))
        req=dict(cmd=b,delta=proposal,prefix=d["observed"][l,:1])
        def solve(n):
            return replay(r,i,h,n,req,rep=rep,assert_closed=False)
        z,n,g=solve(8);calls+=n;gap=max(gap,g)
        if check:
            q,m,g0=solve(sub);repeats+=m
            gap=max(gap,g0,float(abs(q-native[l]).max()))
        combined.append(z)
    plant.robot.cache_clear()
    assert gap<1.e-10,gap
    return np.stack((native,np.stack(combined))),dict(n=calls,repeated=repeats,gap=gap)
def grade(y):
    n=len(y)
    assert y.shape==(n,2,8,len(NAMES),56)and np.isfinite(y).all()
    hit=masks(y,y[:,:,:,:1])
    d=y-y[:,:,:,:1]
    rows=[];units=[];gates=[]
    for j,name in enumerate(NAMES):
        for label,a in (("all",slice(None)),("source2",slice(0,8,2)),("source4",slice(1,8,2))):
            for field in ("strict","task","rms","peak","full","window","high"):
                cells=hit[field][:,:,a,j]
                z=cells.any(2) if field=="high"else cells.all(2)
                rows.append(dict(source=label,method=name,metric=field,n=n,old=int(z[:,0].sum()),
                       den8=int(z[:,1].sum()),gained=int((z[:,1]&~z[:,0]).sum()),lost=int((z[:,0]&~z[:,1]).sum()),
                       changed_cells=int((cells[:,0]!=cells[:,1]).sum()),cells=cells[:,0].size))
            for col,unit,scale in ((1,"mm",1.),(4,"mm",1.),(5,"mm",1.),(6,"mA",1000.),(12,"mNm",1000.),
                                   (18,"mA",1000.),(24,"mNm",1000.)):
                p=d[:,:,a,j,col:col+1 if col<6 else col+6]
                b=abs(p[:,1]-p[:,0])*scale
                changes=((p[:,0]>1.e-7)!=(p[:,1]>1.e-7)) if col>=2 else ((p[:,0]<-1.e-7)!=(p[:,1]<-1.e-7))
                units.append(dict(source=label,method=name,start=col,unit=unit,count=b.size,mae=b.mean(),
                     p95=np.quantile(b,.95),maximum=b.max(),switched=int(changes.sum())))
        for l,(root,i)in enumerate(POP[:n]):
            z=hit["full"][l,:,:,j]
            gates.append(dict(root=root,parent=i,method=name,old=int(z[0].all()),den8=int(z[1].all()),
                   changed=int((z[0]!=z[1]).sum())))
    return dict(scores=rows,errors=units,parents=gates)
def summarize(out):
    rows=[];checks=[]
    for r,i in POP[::BLOCK]:
        p=dep(tag(r,i))
        with np.load(p/"resolution.npz")as f:rows.append(f["y"])
        checks.append(json.loads((p/"result.json").read_text()))
    q=grade(np.concatenate(rows))
    for k,v in q.items():export(out/(k+".csv"),v)
    result(dict(n=len(POP),calls=sum(z["n"]for z in checks),replications=sum(z["repeated"]for z in checks),
          gap=max(z["gap"]for z in checks)))
if __name__=="__main__":
    out=Path(os.environ["MX_OUT"])
    if sys.argv[1]=="summary":summarize(out)
    else:
        r,i=map(int,sys.argv[1:]);v=[];a=[]
        for j in range(i,i+BLOCK):
            y,b=assess(r,j,j==0);v.append(y);a.append(b)
        np.savez(out/"resolution.npz",y=np.stack(v))
        result(dict(n=sum(x["n"]for x in a),repeated=sum(x["repeated"]for x in a),gap=max(x["gap"]for x in a)))
