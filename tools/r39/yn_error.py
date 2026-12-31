"""Features visible at t24, and a disjoint supervised matrix of downstream action errors."""
from mx_yaports import F,GROUP,key,DIR,Task,verify,dep,result,export,os,np,json,sys,Path,TOP
from mx_ybfit import arrays,sources,legal
from mx_ybpredict import F0
from kv_learn import stats,standard,nn,torch,tensors,save,setup,optimize
from zt_model import block,put
from wa_fields import length
NORM=1.e-7/.0003
FEATURES=tuple(dict.fromkeys(F+F0+("yn_error.py","mx_yaports.py","mx_ybfit.py","mx_ybpredict.py","kv_learn.py","zt_model.py",
    TOP/"experiments/r39/yn_method.md",DIR/"yadirect/summary/done.json",DIR/"yaports/summary/done.json")))
def scale(s):
    return np.tile((s/s.max(-1,keepdims=True))**.45,(1,1,8))
def norm(x):return x/np.maximum(length(x)[...,None],NORM)
def moments(s,d,y):
    su=s[:,:,None,None,None,:]
    c=y*su;b=d[:,:,None,None]*su
    q=(c-b)/(length(c)[...,None]+length(b)[...,None]+NORM)
    return np.swapaxes(q,-1,-2)@q/q.shape[-2]
def inputs(h,aux,X,K,g,past,s):
    n,m=h.shape[:2]
    assert h.shape[-2:]==(25,197)and X.shape[-2:]==(39,61)
    s=scale(s)
    # Unit directions for the 24 motor costs and competing peak times. Neither contains a true peak.
    a=g[...,6:,:]*s[...,None,:]
    z=X[...,5:,31:43]
    p=np.maximum(past[...,1:],X[...,30:43][...,1:].max(-2))
    order=np.argsort(-z,axis=-2)[...,:4,:]
    high=np.take_along_axis(z,order,-2)
    Kp=K[...,5:,31:43,:].astype(float)
    J=np.take_along_axis(Kp,order[...,None],-3)*s[...,None,None,:]
    V=np.concatenate((a,J.reshape(n,m,48,48)),2)
    count=np.log1p(length(V));amp=norm(V)
    slack=(p[...,None,:]-high)/(.00045+.02*p[...,None,:])
    support=np.concatenate((np.zeros((n,m,24)),np.arcsinh(slack).reshape(n,m,48)),-1)
    # Joint identity, cost or alternate time, and time support are given as separate clues.
    times=np.concatenate((np.full((n,m,24),-1.),(order+5.).reshape(n,m,48)/39.),-1)
    base=g[...,6:,:]
    match=np.sum(amp*norm(np.tile(a,(1,1,3,1))),-1)
    row=np.stack((count,support,times,match),-1)
    values=np.concatenate((aux,past,np.log(s[...,:6])),-1)
    return dict(h=h,aux=values,forecast=X,row=row,atom=amp,scale=s)
def features(k):
    z=legal(k);v=[];d=[]
    for i in range(0,GROUP[k][1],12):
        x,K=arrays(k,i)
        with np.load(verify(DIR/"yadirect"/key(k,i))/"observed.npz")as f:G=f["gradients"][:,:,0]
        s=slice(i,i+12)
        v.append(inputs(z["h"][s],z["aux"][s],x,K,G,z["past"][s],z["scale"][s]));d.append(G)
    out={k0:np.concatenate([item[k0]for item in v])for k0 in v[0]}
    out["baseline"]=np.concatenate(d)
    return out
def target(k,legal):
    x=[];probes=[];g=legal["baseline"]
    rng=np.random.default_rng(67210);v=rng.normal(size=(48,16));v/=length(v.T)[None]
    gap=0.
    for i in range(0,GROUP[k][1],4):
        s=slice(i,i+4)
        with np.load(verify(DIR/"yaports"/key(k,i))/"response.npz")as p:y=p["G"]
        q=legal["scale"][s]
        a=moments(q,g[s,:,6:],y[...,6:,:])
        x.append(a)
        c=y[...,6:,:]*q[:,:,None,None,None];b=g[s,:,None,None,6:]*q[:,:,None,None,None]
        e=(c-b)/(length(c)[...,None]+length(b)[...,None]+NORM)
        gap=max(gap,float(abs(((e@v)**2).mean(-2)-((a@v)*v).sum(-2)).max()))
    A=np.concatenate(x)
    assert gap<1.e-10 and np.isfinite(A).all()
    return dict(t=A.mean((2,3)),near=A[:,:,:,0].mean(2),far=A[:,:,:,1].mean(2)),gap
def load_data(k,truth=False):
    p=verify(DIR/"ynbasis"/k)
    with np.load(p/("targets.npz"if truth else"features.npz"))as f:return dict(f)
