"""Time alignment of forward sensitivities, peak selection and held-mechanism teacher."""
from zs_read import (GROUP,EPS,IDX,PEAK,PEAK_ID,READ,subset,files,dataset,clocks,alignment,
                     basis,matrix,DIR,verify,Task,result,dep,np)
from mx_ztpeaks import PF,N,batches
from kv_learn import stats,standard
TF=READ+PF+("zt_input.py",)
def inputs_for(k,num=None):
    if num is None:num=GROUP[k][1]
    assert num%N==0
    return files(k,num)+tuple(DIR/g/t/"done.json"for t in batches(k)[:num//N]for g in ("ztbasis","ztpeaks"))
def timed_trace(k,num=None,gradient=True,frame=False):
    if num is None:num=GROUP[k][1]
    x,t=dataset(k,num,gradient)
    assert num%N==0
    record=[];jac=[]
    for h,start in enumerate(range(0,num,N)):
        name=k+str(start);idx=slice(start,start+N)
        with np.load(verify(DIR/"ztpeaks"/name)/"peaks.npz")as f:
            exact=f["peak"];approx=f["frame"]
            np.testing.assert_allclose(x["ref"][idx,...,30:43],approx,atol=1.e-9,rtol=0.)
            np.testing.assert_allclose(x["base"][idx,:,0][...,PEAK],np.maximum(exact.max(-2),f["past"]),atol=1.e-9,rtol=0.)
            x0=x["ref"][idx].copy()
            if not frame:x0[...,30:43]=exact
            record.append(x0)
            if gradient:
                with np.load(verify(DIR/"ztbasis"/name)/"vectors.npz")as q:
                    np.testing.assert_allclose(q["ref"],x["ref"][idx],atol=1.e-9,rtol=0.)
                    W=q["jac"]
                if not frame:W[...,30:43,:]=f["jac"]
                jac.append(W)
    x["integrated"]=np.concatenate(record)
    if gradient:x["W"]=np.concatenate(jac)
    return x,t
def plane(h):
    v=h[...,72:];p=h[...,:72].reshape(*h.shape[:-1],6,12)
    pre=np.concatenate([v[...,5:6]-v[...,6:7],v[...,1:3],p[...,3],p[...,9]],-1)
    a=(pre*pre).sum(-2);b=(pre[...,20:,:3]**2).sum(-2)
    return np.concatenate([a[...,0:1],b[...,0:1],a[...,1:3].sum(-1,keepdims=True),
                           b[...,1:3].sum(-1,keepdims=True),a[...,3:]],-1)
def supervision(d):
    # Uncertainty refers to two independently drawn future sensor traces. It excludes the past.
    tm=clocks(d["hold"],d["level"][...,PEAK])
    pk=np.eye(40,dtype="f")[tm+1].mean(2)
    return dict(y=d["level"].mean(2),peak=pk,w=np.ascontiguousarray(np.moveaxis(d["derivative"].mean(2),-3,-1)),
                G=d["G"].mean(2),sd=abs(d["G"][:,:,0]-d["G"][:,:,1])*.5,
                trajectory=d["hold"].mean(2))
def encode(x):
    z=x["integrated"]
    h=x["h"]
    aux=np.concatenate([x["aux"],x["past"],x["scale"],x["q"][...,0,:]],-1)
    # Include full time-varying pose and the earlier learned forecast as a deployment input.
    ref=np.concatenate([z,x["corrected"]-x["ref"],x["q"]],-1)
    return dict(h=h,aux=aux,ref=ref,X=z,W=x["W"],past=x["past"],square=plane(h))
def rms(x,axis):
    return np.sqrt(np.mean(x*x,axis=axis,dtype=float)).clip(1.e-8).astype("f")
def scales(x,y):
    s={}
    for k in ("h","aux","ref"):
        s[k+"0"],s[k+"1"]=stats(x[k])
    s["center"]=rms(y["trajectory"]-x["X"],(0,1,2))
    s["w0"]=rms(x["W"],(0,1,2,4))
    s["w1"]=rms(y["w"]-x["W"],(0,1,2,4))
    s["g0"]=rms(y["G"],(0,1,3))
    s["inc"]=rms(y["G"][:,1]-y["G"][:,0],(0,2))
    # Release can be structurally zero for the entire fitting panel.
    # Give its derivative the same physical force scale as the full peak, without deleting the row.
    for k in ("g0","inc"):
        s[k][5]=max(s[k][5],s[k][4])
    s["p0"]=np.maximum(s["center"][30:43],1.e-5)
    return s
def design(x,s):
    ctx=[standard(x[k],s[k+"0"],s[k+"1"])for k in ("h","aux","ref")]
    return (*ctx,x["X"],x["W"],x["past"],x["square"])
def target(y):return (y["trajectory"],y["w"],y["G"],y["sd"],y["peak"])
def deployment(packet,b,W,lift,net,peak,J):
    from zs_basis import indicators
    x=indicators(packet,b,W,lift,net)
    x["W"]=(W.reshape(-1,234)@matrix()).reshape(39,49,60)
    x["integrated"]=x["ref"].copy()
    if peak is not None:
        x["integrated"][:,30:43]=peak;x["W"][:,30:43]=J
    return encode({k:v[None,None]for k,v in x.items()})
