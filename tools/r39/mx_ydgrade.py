"""Estimate controllability of peaks. Report concrete prediction errors and diagnostic crossings separately."""
from mx_ydpredict import *
from mx_ybgrade import truth,risks
from mx_yafactor import fields,comparison,splits,token,SCALES,av
from zs_read import IDX,clocks,PEAK
from mx_ybfit import key
from mx_flow import TOP
YB=("joint","winner","recurrent","physical")
def measured(k):
    y=[];p=[];obs=[];n=GROUP[k][1]
    for j in range(n):
        with np.load(verify(DIR/"wameasure"/token(k,j,0))/"response.npz")as f:
            x=f["hold"];levels=f["y"][:,:,0][:,:,IDX][:,:,PEAK]
            m=clocks(x,levels)+1
            y.append(m);p.append(levels)
        if j%4==0:
            with np.load(verify(DIR/"yaports"/key(k,j))/"response.npz")as v:
                d=v["parts"][...,PEAK,:]
                a=np.stack((d[...,0]+d[...,1],d[...,0]-d[...,1]),-1)
                obs.append(a.swapaxes(-2,-3))
    o=np.concatenate(obs)
    assert o.shape==(n,2,2,2,13,48,2),o.shape
    return np.stack(y),np.stack(p),o
def includes(k):
    with np.load(verify(DIR/"ybpredict"/k[0])/(k[1]+".npz"))as z:
        return dict(G=z["G"][...,:48],prob=z["prob"],z=z["z"][...,30:43],W=z["W"][...,30:43,:])
def winners(p,z):
    x=np.concatenate((p[:,:,None],z),2)
    return np.eye(40,dtype="f")[x.argmax(2)]
def read(k,kind):
    if kind.startswith("yb_"):return includes((kind[3:],k))
    with np.load(verify(DIR/"ydpredict"/kind)/(k+".npz"))as z:return dict(z)
def routed(q,prob):
    w=prob[...,1:]
    if w.ndim==5:return np.einsum("nhbpj,nhjpc->nhbpc",w,q)
    return np.einsum("nhpj,nhjpc->nhpc",w,q)[:,:,None]
def score(x,t,m,past):
    V=x["z"].astype(float);J=x["W"].astype(float)
    prob=x["prob"].astype(float)
    seen=prob[...,6:].sum(-1)[:,:,None];prefix=(m>=6)
    a=seen>=.5;b=prefix
    levels=np.concatenate((past[:,:,None],V),2)
    z=(levels-levels.max(2,keepdims=True))
    f=lambda q:av(q[...,1:])
    d=dict(active=f(prefix),inferred=f(np.broadcast_to(a,prefix.shape)),brier=f((seen-b)**2),
            dropped=f(b&~a),spurious=f(~b&a),when=f(prob.argmax(-1)[:,:,None]!=m))
    for j,h in enumerate(("small","wide")):
        r=SCALES[j]
        actual=t[:,:,:,j]
        changes=np.stack([np.maximum((z[:,:,1:,:,None]+u*J*r).max(2),z[:,:,0,:,None])for u in [1.,-1.]],-1)
        base=x["G"][:,:,PEAK]
        linear=np.stack((base*r,-base*r),-1)
        for name,v in (("finite",changes),("linear",linear)):
            error=v[:,:,None]-actual
            for suffix,q in (("all",slice(1,13)),("I",slice(1,7)),("T",slice(7,13))):
                e=error[...,q,:,:];ref=actual[...,q,:,:]>1.e-7;test=v[:,:,None,q,:,:]>1.e-7
                code=h+"_"+name+"_"+suffix
                d[code+"_rmse"]=np.sqrt(av(e*e))*1000.
                d[code+"_sign"]=av(test!=ref)
                d[code+"_fp"]=av(~ref&test)
                d[code+"_fn"]=av(ref&~test)
    return d
def diagnostic(q,W,V,truth,where,pk,P):
    model=q["W"].astype(float)
    measured=W[...,30:43,:]
    prob=q["prob"]
    observed=np.eye(40)[where]
    means=winners(pk,q["z"])
    parts={"model":q["G"][:, :,None,PEAK],"true_time":routed(model,observed),
      "true_change":np.einsum("nhpj,nhbjpc->nhbpc",prob[...,1:],measured),
      "both":np.einsum("nhbpj,nhbjpc->nhbpc",observed[...,1:],measured),
      "point":routed(model,means),"posterior":routed(model,prob)}
    out={}
    y=truth[...,PEAK,:]
    for name,v in parts.items():
        d={}
        for field,a in (("I",slice(1,7)),("T",slice(7,13))):
            b=v[...,a,:];c=y[...,a,:]
            d[field+"_sign"]=av((b@P>1.e-7)!=(c@P>1.e-7))
            d[field+"_rms"]=np.sqrt(av((b-c)**2))*SCALES[0]*1000.
        out[name]=d
    return out
def run(k,out):
    Y,G,W,V,g,x0,K,P=truth(k);where,levels,real=measured(k)
    past=legal(k)["past"]
    assert np.isfinite(levels).all() and np.isfinite(past).all()
    # The legal past can differ from the actual metered peak. Retain that discrepancy in causal scoring.
    mismatch=abs(np.maximum(V[:,:,:,:,30:43].max(-2),past[:,:,None])-levels)
    n=len(g);ma={};mb={};diag={}
    for name0 in ("analytic",*("yb_"+q for q in YB),*STYLES):
        if name0=="analytic":
            z=x0[:,:,:,30:43]
            q=dict(G=g,z=z,W=K[:,:,:,30:43],prob=winners(past,z))
        else:q=read(k,name0)
        assert np.isfinite(q["G"]).all()
        ma[name0]=score(q,real,where,past)
        mb[name0]=risks(np.broadcast_to(q["G"][:,:,None].astype(float),G[:,:,:,0].shape),G[:,:,:,0],P)
        if name0 in ("analytic","yb_joint","event","hard"):
            diag[name0]=diagnostic(q,W,V,G[:,:,:,0],where,past,P)
    for file,vals in (("events",ma),("gradients",mb)):
        a,b=comparison(vals,splits(k,n),"event",65921)
        export(out/(file+".csv"),a);export(out/(file+"_pairs.csv"),b)
    rows=[];pairs=[]
    for name0,v in diag.items():
        a,b=comparison(v,splits(k,n),"model",65922)
        rows.extend(dict(net=name0,**x)for x in a);pairs.extend(dict(net=name0,**x)for x in b)
    export(out/"diagnosis.csv",rows);export(out/"diagnosis_pairs.csv",pairs)
    result(dict(split=k,n=n,methods=len(ma),legal_past_gap=float(mismatch.max()),past_affected=float((mismatch>1.e-7).mean())))
def plan():
    f=F+("mx_ydgrade.py","mx_ybgrade.py","mx_yafactor.py","wa_metrics.py",DIR/"ydpredict/summary/done.json")
    f+=tuple(DIR/"ydpredict"/k/"done.json"for k in STYLES)+tuple(DIR/"ybpredict"/k/"done.json"for k in YB)
    q={}
    for k in SPLITS:
        u=tuple(DIR/"yaports"/key(k,i)/"done.json"for i in range(0,GROUP[k][1],4))
        b=tuple(DIR/"wameasure"/token(k,i,0)/"done.json"for i in range(GROUP[k][1]))
        q[k]=Task("mx_ydgrade.py",(k,),files=f+sources(k)+u+b+(DIR/"wabase"/k/"done.json",))
    q["summary"]=Task("mx_ydgrade.py",("summary",),tuple(q));return q
if __name__=="__main__":
    out=Path(os.environ["MX_OUT"])
    if sys.argv[1]=="summary":
        a=[json.loads((dep(t)/"result.json").read_text())for t in SPLITS];result(dict(n=sum(v["n"]for v in a),methods=len(STYLES)+len(YB)+1))
    else:run(sys.argv[1],out)
