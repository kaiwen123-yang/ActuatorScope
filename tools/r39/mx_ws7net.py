"""Evaluate the cost of keeping the measurement channel fixed while pricing an alternative brake."""
from mx_ws7value import (S,TIMES,TYPES,METHODS,LABELS,chunks,which,origin,ROOTS,ROOTS0,DIR,Task,dep,verify,
     result,np,torch,setup,checksum,json,os,sys,Path,export,time,STEP,cuda,triple,PRE,stamp)
from ws7_grid import noise,DENSE,COUNT,bank
from mx_ws7score import ALL,GROUP
F=S+("mx_ws7value.py","mx_ws7score.py",DIR/"ws7value/summary/done.json")
def check(r,h,d,z,receipt,old,prior):
    n=len(z)
    assert z.shape==(n,2,3,3,32,8,2)
    assert np.array_equal(z[:,:,0,1],z[:,:,0,2])
    assert np.array_equal(z[...,1]//7,z[...,0]//7)
    w,e=noise(r,h,n);x=d["params"]
    H,V=triple(x,PRE[d["pre"]],w,DENSE)
    t=torch.as_tensor(z[...,0].reshape(n,-1,32,8).astype(int),device="cuda")
    p=stamp(H,e,t//49)
    q=stamp(H,e,t//49,t//7%7)
    assert checksum(stamp(H,e))==receipt["h4"]
    assert checksum(torch.cat([p,q],-1).reshape(n,2,3,3,256,14))==receipt["h11"]
    P=np.arange(n).reshape(n,1,1,1,1,1,1)
    I=np.arange(32).reshape(1,1,1,1,32,1,1)
    y=V.flatten(2,4).cpu().numpy()[P,I,z,:3]
    errors=[]
    for b,k in enumerate(METHODS):
        for it,label in ((0,"direct"),(2,"look")):
            for idx,suffix in enumerate(("_seven","")):
                a=label+suffix
                np.testing.assert_array_equal(z[:,b,2,it,:,:,idx],old[:,b*len(LABELS)+LABELS.index(a)])
                errors.append(float(abs(y[:,b,2,it,:,:,idx]-prior[:,ALL.index(k+"_"+a)]).max()))
    assert max(errors)<1.e-9
    return y,max(errors)
def work(r,j,out):
    setup(64962);k=which(r,j);before=verify(DIR/"ws7act"/k)
    values=np.load(verify(DIR/"ws7score"/k)/"physical.npz")["y"]
    v=verify(DIR/"ws7value"/k)
    stamps=json.loads((v/"result.json").read_text())["ticks"]
    rows=[];got=[];ids=[];errors=[]
    for n,h in enumerate(range(j,j+4*STEP,STEP)):
        fn=which(r,h)+".npz"
        d=origin(r,j,h);x=dict(np.load(v/fn));z=x["plan"]
        y,gap=check(r,h,d,z,stamps[n],np.load(before/fn)["program"],values[n*STEP:(n+1)*STEP])
        errors.append(gap);rows.append(y);got.append(x["expected"]);ids.append(z)
    a=np.concatenate(rows);base=values[:,0]
    np.savez(out/"results.npz",values=a,baseline=base,program=np.concatenate(ids),expected=np.concatenate(got))
    result(dict(root=r,start=j,n=len(a),gap=max(errors),measured=int(np.prod(a.shape[:-1])),
          previous=len(a)*8*32*8,hashes=len(stamps)*2))
def analyze(d,scope):
    y,b,z,g=[np.concatenate([q[k]for q in d])for k in ("values","baseline","program","expected")]
    n=len(y);assert n==2*COUNT and np.isfinite(y).all()
    records=[];rows=[];stats=[];closure=0.
    for group,ix in GROUP.items():
        for m,model in enumerate(METHODS):
            for t,when in enumerate(TIMES):
                pred=np.take(g[:,m,t],ix,axis=1)
                for stage,h in enumerate(("second","stop")):
                    q=np.take(y[:,m,t,:,:,:,stage],ix,axis=2);old=b[:,None,ix,:,:]
                    a=np.take(z[:,m,t,:,:,:,stage],ix,axis=2)
                    delta=q-old;worst=delta[...,1:].max((2,3,4))
                    valid=((delta[...,0].max((2,3))< -1.e-7)&(worst<=1.e-7))
                    fail=(delta.max((2,3,4))>1.e-7)
                    same=a[:,1]//49==a[:,2]//49
                    assert np.all(a[:,1][same]==a[:,2][same])
                    total=(q[:,0]-q[:,2])[...,0]
                    expect=(q[:,0]-q[:,1])[...,0]
                    info=(q[:,1]-q[:,2])[...,0]
                    gap=float(abs(total-expect-info).max())
                    closure=max(closure,gap)
                    if when==5:assert not info.any()and same.all()
                    for label,i,j,x,p in (("A-D",2,0,total,pred[...,0]),("N-D",1,0,expect,None),("A-N",2,1,info,pred[...,1])):
                        change=a[:,i]//49!=a[:,j]//49
                        assert not x[~change].any()
                        diff=x.mean((1,2));stats.append(diff)
                        rows.append(dict(scope=scope,group=group,model=model,packet=when,stage=h,contrast=label,
                             n=n,conditions=change.size,changed=int(change.sum()),parents=int(change.any((1,2)).sum()),
                             forecast_mrad=float(p.mean())if p is not None else "",net_mrad=float(diff.mean()),
                             improved=(diff>1.e-7).sum(),lost=(diff< -1.e-7).sum(),active_mrad=x.sum()/max(1,change.sum())))
                    for j,k in enumerate(TYPES):
                        records.append(dict(scope=scope,group=group,model=model,packet=when,stage=h,method=k,n=n,
                              complete=valid[:,j].sum(),violations=fail[:,j].sum(),burden=(worst[:,j]>1.e-7).sum(),
                              mean_mrad=q[:,j,:,:,0].mean(),net_mrad=-delta[:,j,:,:,0].mean()))
    rng=np.random.default_rng(64963);T=np.stack(stats,1)/n
    sims=[]
    for _ in range(32):
        W=np.hstack([rng.multinomial(COUNT,np.full(COUNT,1./COUNT),size=500)for _ in range(2)])
        sims.append(W@T)
    for v,(l,u)in zip(rows,np.quantile(np.vstack(sims),[.025,.975],axis=0).T):v.update(low=l,high=u)
    assert closure<1.e-9
    return records,rows,closure
def close(out):
    logs=[];summary=[];effects=[];gaps=[]
    for rs,scope in ((ROOTS0,"previous"),(ROOTS,"new")):
        data=[]
        for r,j in chunks():
            if r not in rs:continue
            p=dep(which(r,j));data.append(dict(np.load(p/"results.npz")));logs.append(json.loads((p/"result.json").read_text()))
        a,b,c=analyze(data,scope);summary.extend(a);effects.extend(b);gaps.append(c)
    export(out/"policies.csv",summary);export(out/"effects.csv",effects)
    result(dict(n=sum(v["n"]for v in logs),closure=max(gaps),gap=max(v["gap"]for v in logs),
       **{k:sum(v[k]for v in logs)for k in ("measured","previous","hashes")}))
def plan():
    q={}
    for r,j in chunks():
        k=which(r,j)
        names=("ws7value","ws7act","ws7score","wwbase"if r in ROOTS0 else"ws7prep")
        q[k]=Task("mx_ws7net.py",(r,j),files=F+tuple(DIR/g/k/"done.json"for g in names),gpu=3600)
    q["summary"]=Task("mx_ws7net.py",("summary",),tuple(q))
    return q
if __name__=="__main__":
    out=Path(os.environ["MX_OUT"])
    if sys.argv[1]=="summary":close(out)
    else:work(int(sys.argv[1]),int(sys.argv[2]),out)
