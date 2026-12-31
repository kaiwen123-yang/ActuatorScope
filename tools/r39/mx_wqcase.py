"""Allow the second action to spend a fraction of the first action's estimated favorable changes.
This is an internal allocation rule. The external comparator remains the original hold trajectory."""
from wq_budget import REF,models,context,solve
from mx_wncase import (IDS,OPTIONS,source,GRID,tag,play,weigh,load_control,sw_sample,packseq,joint_contact,
    DIR,verify,result,Task,dep,export,np,os,sys,Path,json)
NAMES=("hold","early_only","original","strict","remaining","conservative","favorable","posterior","multiplier",
       "peaks","large_reserve","median","single_contact")
F=REF+("mx_wncase.py","mx_wqcase.py",DIR/"wncase/summary/done.json")
def proposals(s,r,i,m,w,observer,reader,early,coef,u,z):
    if not u.any():return np.repeat(z[None],len(NAMES)-3,axis=0),np.zeros((len(NAMES)-3,6))
    ctx,q=context(s,r,i,m,w,observer,reader,early,coef,u)
    mx=q.max(0);avg=q.mean(0);robust=q[2:].max(0)
    # Keep the maximum predicted debit. Vary only the discount on headroom unless explicitly ablating the state model.
    scaled=mx.copy();scaled[6:18]=np.where(mx[6:18]>0,6.*mx[6:18],mx[6:18])
    mixed=avg.copy();mixed[6:18]=np.maximum(mx[6:18],avg[6:18])
    cases=((mx,0.,False),(mx,.50,False),(mx,.20,False),(mx,.80,False),
          (robust,.50,False),(scaled,.50,False),(mx,.50,True),(mixed,.75,True),
          (np.median(q,axis=0),.5,False),(q[2],.50,False))
    v,state=map(np.stack,zip(*(solve(ctx,u,z,a,b,c)for a,b,c in cases)))
    assert np.max(abs(v+u[None,10:]))<=.005001
    assert not v[:,:5].any()and np.isfinite(v).all()and np.isfinite(state).all()
    return v,state
def lock(r,i,out):
    m,ws,n,reader,_,_,early,_,coef=models()
    selected=source(r,i);s=sw_sample(r,i);v=OPTIONS.index("primary")
    u=selected["u"][:,v];z=selected["z"][:,v]
    assert u.any()
    moves,meta=map(np.stack,zip(*(proposals(s,r,i,m,w[0],n,reader,early,coef,u[j],z[j])for j,w in enumerate(ws))))
    controls=np.concatenate([np.zeros((3,2,39,6)),z[:,None],moves],1)
    assert controls.shape==(3,len(NAMES),39,6)
    np.savez(out/"actions.npz",u=u,z=controls,program=meta)
    result(dict(root=r,parent=i,names=NAMES,status=int((meta[...,0]!=0).sum()),gap=float(meta[...,1].max())))
def grid(s,r,i,d,reps):
    ws=weigh();m=load_control(["fuse"]);calls=0;values=[]
    for a in reps:
        rows=[]
        for h,w in enumerate(ws):
            for den in (2,4):
                observed={};cells=[]
                for j,v in enumerate(d["z"][h]):
                    u=d["u"][h]if j else np.zeros((49,6))
                    k=u.tobytes(),v.tobytes()
                    if k not in observed:
                        y,cmd=play(s,m,w[0],r,i,u,v,den,a)
                        if not j:anchor=cmd[:18]
                        if j==1 or (j==0 and not d["u"][h].any()):base=cmd[:30]
                        if j:np.testing.assert_array_equal(base,cmd[:30])
                        np.testing.assert_array_equal(anchor,cmd[:18])
                        observed[k]=y;calls+=1
                    cells.append(observed[k])
                rows.append(cells)
        values.append(rows)
    return np.stack(values),calls
def test(r,i,out):
    d=dict(np.load(dep(tag(r,i))/"actions.npz"));s=sw_sample(r,i)
    y,n=grid(s,r,i,d,(0,1))
    orig=verify(DIR/"wmtrial"/("x"+tag(r,i)))
    old=np.load(orig/"scored.npz")["y"][:,:,[OPTIONS.index(t)for t in ("hold","early_alone","primary")]]
    q=y.reshape(2,3,2,len(NAMES),40).transpose(1,0,2,3,4).reshape(3,4,len(NAMES),40)
    gap=float(abs(old-q[:,:,:3]).max());assert gap<1.e-8
    np.savez(out/"scores.npz",y=y);result(dict(root=r,i=i,calls=n,gap=gap,comparisons=36))
def measure(y,r,i):
    b=y[:,:,:1];q=joint_contact(y,b);delta=y-b
    tab=[]
    for j,key in enumerate(NAMES):
        gap=delta[:,:,j]
        other=gap[...,16:]
        tab.append(dict(root=r,parent=i,name=key,draws=len(y),cells=len(y)*6,task=q["task"][:,:,j].sum(),
             joint=q["joint"][:,:,j].sum(),large=(q["joint"][:,:,j]&(-gap[...,1]>.01)).sum(),
             full_draws=q["joint"][:,:,j].all(1).sum(),
             large_draws=(q["joint"][:,:,j]&(-gap[...,1]>.01)).all(1).sum(),high=q["over5"][:,:,j].any(1).sum(),
             min_N=-gap[...,1].max(),mean_N=-gap[...,1].mean(),fifth_mA=1000.*gap[...,20].mean(),
             worst_fifth_mA=1000.*gap[...,20].max(),fifth_rise=(gap[...,20]>1.e-7).sum(),other_rise=(np.delete(other,4,-1)>1.e-7).sum()))
    return tab
def summary(out):
    rows=[];stats=[];reports=[];tests=[];diagnosis=[]
    for r,i in IDS:
        q=dep(tag(r,i));p=dep("x"+tag(r,i));tests.append(json.loads((q/"result.json").read_text()))
        a=np.load(q/"actions.npz");diagnosis.append(a["program"])
        y=np.load(p/"scores.npz")["y"]
        rows.extend(measure(y,r,i))
        reports.append(json.loads((p/"result.json").read_text()))
    hist=np.vstack(diagnosis)
    for j,key in enumerate(NAMES):
        v=[a for a in rows if a["name"]==key]
        stats.append(dict(method=key,n=len(v),cells=sum(a["cells"]for a in v),joint=sum(a["joint"]for a in v),
          all12=sum(a["joint"]==12 for a in v),large12=sum(a["large"]==12 for a in v),risen=sum(a["high"]>0 for a in v),
          updated=int((hist[:,j-3,4]>0).sum())if j>=3 else 0,spent=int(hist[:,j-3,5].sum())if j>=3 else 0,
          avg_N=np.mean([a["mean_N"]for a in v])))
    export(out/"cases.csv",rows);export(out/"methods.csv",stats)
    result(dict(n=len(IDS),methods=len(NAMES),calls=sum(a["calls"]for a in reports),checks=sum(a["comparisons"]for a in reports),
       replay=max(a["gap"]for a in reports),numerical=max(a["gap"]for a in tests),flags=sum(a["status"]for a in tests)))
def plan():
    q={}
    for r,i in IDS:
        name=tag(r,i)
        q[name]=Task("mx_wqcase.py",("plan",r,i),files=F+(DIR/"wmtrial"/name/"done.json",))
        q["x"+name]=Task("mx_wqcase.py",("test",r,i),(name,),files=(DIR/"wmtrial"/("x"+name)/"done.json",))
    q["summary"]=Task("mx_wqcase.py",("report",),tuple(q))
    return q
if __name__=="__main__":
    out=Path(os.environ["MX_OUT"])
    if sys.argv[1]=="report":summary(out)
    else:dict(plan=lock,test=test)[sys.argv[1]](int(sys.argv[2]),int(sys.argv[3]),out)
