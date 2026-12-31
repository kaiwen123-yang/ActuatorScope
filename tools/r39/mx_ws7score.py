"""Paired parent-level evaluation of the 7-packet opportunity, including a signal-source diagnostic."""
from mx_ws7act import (F,chunks,STEP,which,origin,ROOTS,ROOTS0,DIR,verify,Task,dep,result,setup,export,torch,np,os,sys,
                    json,time,Path,witness,verify_stages,ALL,LABELS,METHODS)
from ws7_grid import triple,DENSE,PRE,K,INDEX,bank,generated,REPEAT,COUNT
from mx_wlgrade import parent_metrics,GROUP
from mx_wwlook import LABELS as PRIOR
S=F+("mx_ws7score.py","mx_wlgrade.py","mx_wfgrade.py",DIR/"ws7act/summary/done.json")
def grade(d,w,r,h,ok):
    z=w["program"].astype(int);v=w["diagnosis"].astype(int);n=len(z)
    verify_stages(z)
    worlds,_=generated(r,h,n)
    old=bank(d["params"],PRE[d["old"]][:,None],worlds,DENSE)[2]
    current=triple(d["params"],PRE[d["pre"]],worlds,DENSE)[1].flatten(2,4)
    V=current.cpu().numpy()
    parent=np.arange(n)[:,None,None,None];ix=np.arange(32)[None,None,:,None]
    base=old.cpu().numpy()[np.arange(n)[:,None],0,np.arange(32)[None],(d["old"]%7)[:,None],:3]
    b=np.broadcast_to(base[:,None,:,None],(n,1,32,8,3))
    got=lambda a:V[parent,ix,a,:3]
    value=np.concatenate([b,got(z)],1)
    flat=v.reshape(n,8,32,8)
    assert ok.reshape(n,343)[parent,z].all()and ok.reshape(n,343)[parent,flat].all()
    diag=got(flat).reshape(n,2,2,2,32,8,3)
    for j,k in enumerate(METHODS):
        for i,a in enumerate(("direct","look")):
            t=ALL.index(k+"_"+a+"_seven")
            np.testing.assert_array_equal(diag[:,j,i,i],value[:,t])
            assert np.all(v[:,j,i]//49==z[:,t-1,None]//49)
    assert value.shape==(n,len(ALL),32,8,3)and np.isfinite(value).all()
    return value,diag
def run(r,j,out):
    setup(64923);t=which(r,j)
    p=verify(DIR/"ws7act"/t);mask=verify(DIR/"ws7mask"/t)
    notes=json.loads((p/"result.json").read_text());data=[];causal=[];checks=[];actions=[];scores=[]
    for n,h in enumerate(range(j,j+4*STEP,STEP)):
        q=which(r,h)+".npz";d=origin(r,j,h);a=dict(np.load(p/q))
        assert notes["checks"][n]==witness(d,r,h,a["program"])
        y,x=grade(d,a,r,h,np.load(mask/q)["mask"])
        data.append(y);causal.append(x);actions.append(a["program"]);scores.append(a["diagnosis"])
    Y=np.concatenate(data)
    if r in ROOTS0:
        U=np.load(verify(DIR/"wwtest"/t)/"cost.npz")["score"]
        for i,k in enumerate(METHODS):
            for a,b in (("restricted_fixed","direct_fixed"),("restricted","direct")):
                z=Y[:,ALL.index(k+"_"+a)];u=U[:,PRIOR.index(k+"_"+b)]
                checks.append(float(abs(z-u).max()))
        checks.append(float(abs(Y[:,0]-U[:,0]).max()))
    np.savez(out/"physical.npz",y=Y,diag=np.concatenate(causal),plans=np.concatenate(actions),cross=np.concatenate(scores))
    result(dict(root=r,start=j,n=len(Y),old_gap=max(checks,default=0.),checks=3*len(data),
            branches=len(Y)*32*(343+49),logical=int(np.prod(Y.shape[:-1]))))
def summary(d,roots):
    Y,V,Z,X=[np.concatenate([a[k]for a in d])for k in ("y","diag","plans","cross")]
    n=len(Y);assert n==COUNT*2
    rows=[];contrasts=[];samples=[];changes=[];gap=0.
    scope="new"if roots==ROOTS else "previous"
    def add(group,k,label,metric,v):
        sample=v.reshape(n,-1).mean(-1)
        samples.append(sample)
        contrasts.append(dict(scope=scope,group=group,model=k,comparison=label,metric=metric,n=n,
             delta=sample.mean(),increased=(sample>1.e-8).sum(),decreased=(sample< -1.e-8).sum()))
    for group,ix in GROUP.items():
        m=parent_metrics(Y,ix)
        for g,z in (("all",slice(None)),("r31",slice(0,COUNT)),("r32",slice(COUNT,None))):
            for i,name in enumerate(ALL):
                s={k:v[z,i]for k,v in m.items()}
                rows.append(dict(scope=scope,group=group,root=g,method=name,n=len(s["joint"]),settings=len(ix),repeats=8,
                       **{h:int(w.sum())if w.dtype==bool else float(w.mean())for h,w in s.items()}))
        for j,k in enumerate(METHODS):
            I=lambda v:ALL.index(k+"_"+v)
            for title,x,b in (("active","look","direct"),("active7","look_seven","direct_seven"),
                    ("read7","direct","direct_late"),("read11","direct","direct_seven"),
                    ("width","direct_late","restricted"),("total","look","restricted"),
                    ("perfect","bound","direct"),("approx","late_price","direct")):
                for metric in ("gain_mrad","joint","burden","over5","min_mrad"):
                    a=m[metric].astype(float);add(group,k,title,metric,a[:,I(x)]-a[:,I(b)])
            score=lambda name:np.take(Y[:,I(name),:,:,0],ix,axis=1)
            pos=lambda name:np.take(Z[:,I(name)-1],ix,axis=1)
            net=score("direct")-score("look")
            price=score("look_fixed")-score("direct_fixed")
            change=(score("look_fixed")-score("look"))-(score("direct_fixed")-score("direct"))
            add(group,k,"active","price",price);add(group,k,"active","readout",change)
            D=np.take(V[:,j,:,:,:,:,0],ix,axis=3)
            Q=np.take(X[:,j],ix,axis=3)
            DD,DA,AD,AA=[D[:,a,b]for a,b in ((0,0),(0,1),(1,0),(1,1))]
            for label,v in (("brake_given_D",DD-AD),("signal_given_A",AD-AA),
                       ("signal_given_D",DD-DA),("brake_given_A",DA-AA)):
                add(group,k,"active7",label,v)
            gap=max(gap,float(abs(change-price-net).max()),float(abs(DD-AA-(score("direct_seven")-score("look_seven"))).max()))
            early=(pos("look")//49!=pos("direct")//49)
            adjust=(pos("direct")//7!=pos("direct_late")//7)
            changes.append(dict(scope=scope,group=group,model=k,n=n,conditions=n*len(ix)*8,early=early.sum(),
                   parents=early.any((1,2)).sum(),read7=adjust.sum(),source_D=(Q[:,0,0]!=Q[:,0,1]).sum(),
                   source_A=(Q[:,1,0]!=Q[:,1,1]).sum(),better=(net>1.e-7).sum(),worse=(net< -1.e-7).sum()))
    rng=np.random.default_rng(64924);mat=np.stack(samples,1)/n
    out=[]
    for _ in range(32):
        w=np.hstack([rng.multinomial(COUNT,np.full(COUNT,1./COUNT),size=500)for r in roots])
        out.append(w@mat)
    for (lo,hi),z in zip(np.quantile(np.vstack(out),[.025,.975],axis=0).T,contrasts):z.update(low=lo,high=hi)
    assert gap<1.e-8
    return rows,contrasts,changes,gap
def close(out):
    rec=[];values=[];comp=[];updates=[];err=[]
    for roots in (ROOTS0,ROOTS):
        data=[]
        for r,j in chunks():
            if r not in roots:continue
            p=dep(which(r,j));data.append(dict(np.load(p/"physical.npz")))
            rec.append(json.loads((p/"result.json").read_text()))
        v,u,w,q=summary(data,roots);values.extend(v);comp.extend(u);updates.extend(w);err.append(q)
    for name,rows in (("control",values),("contrast",comp),("changes",updates)):export(out/(name+".csv"),rows)
    result(dict(n=sum(v["n"]for v in rec),fresh=COUNT*2,roots=ROOTS,closure=max(err),methods=len(ALL),
        old_gap=max(v["old_gap"]for v in rec),**{k:sum(v[k]for v in rec)for k in ("branches","logical","checks")}))
def plan():
    q={}
    for r,j in chunks():
        v=which(r,j);gs=["ws7act","ws7mask"]+(["wwbase","wwtest"]if r in ROOTS0 else["ws7prep"])
        q[v]=Task("mx_ws7score.py",(r,j),files=S+tuple(DIR/g/v/"done.json"for g in gs),gpu=6800)
    q["summary"]=Task("mx_ws7score.py",("summary",),tuple(q))
    return q
if __name__=="__main__":
    out=Path(os.environ["MX_OUT"])
    if sys.argv[1]=="summary":close(out)
    else:run(int(sys.argv[1]),int(sys.argv[2]),out)
