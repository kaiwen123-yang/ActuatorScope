"""Verify reconstructed histories and quantify their action-level consequences under the same future model."""
from mx_yfpredict import *
from mx_ydgrade import read,measured,truth,PEAK
from mx_yafactor import av,comparison,splits
from mx_ybfit import sources as field_sources
from mx_yaports import token,key
from mx_flow import TOP
BANDS={"pressure":slice(0,1),"current":slice(1,7),"shaft":slice(7,13)}
def path(k,name):
    return dict(np.load(verify(DIR/"yfpredict"/name)/(k+".npz")))
def estimates(k):
    exact=labels(k)
    origin=path(k,"smooth")
    o=origin["raw"];m=exact[...,1,:];s=exact[...,0,:]
    past=dict(raw=o,constant=origin["corrected"],sampled=s.max(-2),no_last=m[...,:24,:].max(-2),
         add_last=np.maximum(o,m[...,24,:]),oracle=m.max(-2))
    levels={"raw":ref(data(k))}
    for name in MODES:
        d=path(k,name)
        np.testing.assert_array_equal(o,d["raw"])
        past[name]=d["peak"];levels[name]=d["q"]
    return past,levels,exact
def stats(h,d,e):
    t=e[...,1,:].max(-2)
    q={}
    for label,z in BANDS.items():
        u=h[...,z]-t[...,z]
        q[label+"_signed"]=1000.*av(u)
        q[label+"_mae"]=1000.*av(abs(u))
        q[label+"_miss"]=av(u< -1.e-7)
        q[label+"_severe"]=av(u< -np.maximum(1.e-7,.05*t[...,z]))
        q[label+"_large"]=av(abs(u)>.01)
        q[label+"_rms"]=1000.*np.sqrt(av(u*u))
        q[label+"_mechanism"]=1000.*av(abs(u[:,1]-u[:,0]))
    return q
def trace(a,t):
    out={}
    for label,z in BANDS.items():
        for i,field in enumerate(("at","peak","mean","rms")):
            q=a[...,i,z]-t[...,i,z]
            out[label+"_"+field+"_mae"]=av(abs(q))*1000.
            out[label+"_"+field+"_last"]=av(abs(q[:,:,24]))*1000.
    return out
def per(past,q,P,Y,where,levels,V):
    z=q["z"].astype(float);W=q["W"].astype(float)
    base=np.concatenate((past[:,:,None],z),2)
    idx=base.argmax(2)
    actual=V[...,30:43].max(3)
    honest=np.maximum(actual,past[:,:,None])
    cause=(abs(honest-levels)>1.e-7)
    result=dict(prefix_causes=av(cause))
    # A peak before the first actionable time has zero derivative on all directions.
    n,g=idx.shape[:2];p=np.arange(n)[:,None,None];u=np.arange(g)[None,:,None];c=np.arange(13)[None,None]
    J=W[p,u,np.maximum(idx-1,0),c]*(idx[...,None]>0)
    for label,d in BANDS.items():
        s=idx[:,:,None,d];a=where[...,d]
        estimate=(J[:,:,None,d]@P)>1.e-7;real=(Y[...,d,:]@P)>1.e-7
        result[label+"_wrong_time"]=av(s!=a)
        result[label+"_wrong_side"]=av((s>=6)!=(a>=6))
        result[label+"_sign"]=av(estimate!=real)
        result[label+"_fp"]=av(estimate&~real);result[label+"_fn"]=av(~estimate&real)
        result[label+"_past"]=av(cause[...,d])
        result[label+"_past_mae"]=av(abs(honest[...,d]-levels[...,d]))*1000.
        result[label+"_missed_peak"]=av((s<6)&(a>=6))
        result[label+"_false_control"]=av((s>=6)&(a<6))
    return result
def work(k,out):
    past,est,t=estimates(k);n=len(t)
    Y,G,W,V,g,x0,K,P=truth(k);where,levels,dose=measured(k)
    assert abs(np.maximum(past["oracle"][:,:,None],V[...,30:43].max(3))-levels).max()<1.e-7
    U=G[:,:,:,0][...,PEAK,:]
    rows=[];pairs=[]
    for f,items in (("record",{a:stats(x,est,t)for a,x in past.items()}),("trace",{a:trace(x,t)for a,x in est.items()})):
        a,b=comparison(items,splits(k,n),"smooth",66283)
        export(out/(f+".csv"),a);export(out/(f+"_pairs.csv"),b)
    for m in ("analytic","yb_joint","event","hard"):
        q=dict(z=x0[...,30:43],W=K[...,30:43,:])if m=="analytic"else read(k,m)
        metrics={a:per(p,q,P,U,where,levels,V)for a,p in past.items()}
        a,b=comparison(metrics,splits(k,n),"smooth",66284)
        rows.extend(dict(future=m,**v)for v in a);pairs.extend(dict(future=m,**v)for v in b)
    export(out/"decision.csv",rows);export(out/"decision_pairs.csv",pairs)
    result(dict(split=k,n=n,models=len(est),maxima=len(past),futures=4,rows=len(rows),pairs=len(pairs)))
def plan():
    f=SIG+("mx_yfgrade.py","mx_yfpredict.py","mx_ydgrade.py","mx_ybgrade.py","mx_yafactor.py",DIR/"yfpredict/summary/done.json",
            DIR/"ydgrade/summary/done.json",DIR/"ybpredict/joint/done.json",DIR/"ydpredict/event/done.json",DIR/"ydpredict/hard/done.json")
    f+=tuple(DIR/"yfpredict"/k/"done.json"for k in MODES)
    q={}
    for k in ("cal","dev"):
        a=tuple(DIR/"wameasure"/token(k,j,0)/"done.json"for j in range(GROUP[k][1]))
        b=tuple(DIR/"yaports"/key(k,j)/"done.json"for j in range(0,GROUP[k][1],4))
        q[k]=Task("mx_yfgrade.py",(k,),files=f+a+b+sources(k,True)+field_sources(k)+(DIR/"wabase"/k/"done.json",))
    q["summary"]=Task("mx_yfgrade.py",("summary",),tuple(q));return q
if __name__=="__main__":
    out=Path(os.environ["MX_OUT"])
    if sys.argv[1]=="summary":
        x=[json.loads((dep(k)/"result.json").read_text())for k in ("cal","dev")]
        result(dict(n=sum(t["n"]for t in x),rows=sum(t["rows"]for t in x),pairs=sum(t["pairs"]for t in x)))
    else:work(sys.argv[1],out)
