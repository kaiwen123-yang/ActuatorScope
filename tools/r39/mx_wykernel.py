"""Time-resolved partial derivative at the original issued command, detached *after* all limits.
K[t,o,s,i] maps a six-axis issued command at s into a physical observable at t. No future truths are used."""
from mx_ztbasis import (GROUP,N,person,prep_code,keys,plant,sw_sample,ensemble,collect,record,load_control,weigh,
                       DIR,basis,np,Task,result,dep,verify,Path,os,sys,json,batches)
from wt_limit import wire,sim,spline
from mx_wtbasis import SOURCES
from zv_fast import BASIS,compress
from qx_stats import export
S=SOURCES+("mx_wtbasis.py","wt_limit.py","mx_wykernel.py","mx_ztbasis.py","mx_ztpeaks.py")
def block(w,fn,B):
    a=fn(w,basis=B,log=True)
    v,j=compress(a,w)
    segments=a["segments"].reshape(39,5,13,49)
    z=segments[np.arange(39)[:,None],segments[...,0].argmax(1),np.arange(13)]
    v[:,30:43]=z[:,:,0];j[:,30:43]=z[:,:,1:]
    return v,j
def operator(w,test=False):
    L=spline()
    y,H=zip(*(block(w,wire(),np.ascontiguousarray(L[:,i:i+8]))for i in range(0,40,8)))
    K=np.concatenate(H,-1)[:,:,:234]
    E=K[:,43:].reshape(234,234)
    np.testing.assert_allclose(E,np.eye(234),atol=1.e-10,rtol=0.)
    D=K[:,:43].copy()
    if not test:return D
    mask=np.repeat(np.arange(39),6)[None,:]>np.arange(39)[:,None]
    lag=float(abs(D.transpose(0,2,1)[mask]).max())
    v,J=zip(*(block(w,sim,B)for B in BASIS))
    F=np.concatenate(J,-1)[:,:,:60]
    G=(D.reshape(-1,234)@F[:,43:].reshape(234,60)).reshape(39,43,60)
    error=abs(G-F[:,:43])
    scaled=float((error/(1.+abs(F[:,:43]))).max())
    drift=float(abs(v[0]-y[0]).max())
    assert max(lag,scaled,drift)<1.e-7,(lag,scaled,drift,float(error.max()))
    return D,lag,scaled,drift,F,v[0]
def sequence(k,j,m,w,nets):
    s=sw_sample(GROUP[k][0],person(k,j));b=[]
    for key in keys(person(k,j)):
        a,d=collect(s,m,w,GROUP[k][0],key,prep_code(k,j))
        v=record(a,d,nets)[0]
        K,lag,chain,common,G,Y=operator(v,True)
        b.append((K.astype("f"),[lag,chain,common],G,Y))
    plant.robot.cache_clear()
    return tuple(map(np.stack,zip(*b)))
def work(k,j,out):
    m=load_control(["fuse"]);w=weigh()[0][0];nets=ensemble("joint")
    t=k+str(j)
    with np.load(verify(DIR/"ztbasis"/t)/"vectors.npz")as f,np.load(verify(DIR/"ztpeaks"/t)/"peaks.npz")as g:
        ref=f["ref"];ref[...,30:43]=g["peak"];base=f["jac"];base[...,30:43,:]=g["jac"]
    K,checks,G,Y=map(np.stack,zip(*(sequence(k,i,m,w,nets)for i in range(j,j+N))))
    assert K.shape==(N,2,39,43,234)and np.isfinite(K).all()
    delta=float((abs(base-G)/(1.+abs(G))).max())
    prior=float(abs(ref-Y).max());assert delta<2.e-6 and prior<1.e-7,(delta,prior)
    np.savez(out/"transport.npz",K=K)
    lag,chain,drift=checks.max((0,1))
    result(dict(k=k,start=j,n=N,lag=lag,chain=chain,drift=drift,previous=delta,common=prior))
def close(out):
    rows=[]
    for k,(r,n)in GROUP.items():
        v=[json.loads((dep(t)/"result.json").read_text())for t in batches(k)]
        assert sum(x["n"]for x in v)==n
        rows.append(dict(split=k,n=n,root=r,**{q:max(x[q]for x in v)for q in ("lag","chain","drift","previous","common")}))
    export(out/"checks.csv",rows)
    result(dict(n=sum(v["n"]for v in rows),shape=[39,43,234],chain=max(v["chain"]for v in rows)))
def plan():
    a={};order=[(k,j)for k,(_,n)in GROUP.items()for j in range(0,n,N)]
    for k,j in order:
        v=k+str(j)
        f=tuple(DIR/g/v/"done.json"for g in ("ztbasis","ztpeaks"))
        a[v]=Task("mx_wykernel.py",(k,j),files=S+f)
    a["summary"]=Task("mx_wykernel.py",("summary",),tuple(a))
    return a
if __name__=="__main__":
    out=Path(os.environ["MX_OUT"])
    if sys.argv[1]=="summary":close(out)
    else:work(sys.argv[1],int(sys.argv[2]),out)
