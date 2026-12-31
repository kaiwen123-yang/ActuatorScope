"""Before fitting, measure the opportunity using only substitutions in the prefix statistic."""
from mx_yfgrade import *
def work0(k,out):
    Y,G,W,V,g,x,K,P=truth(k);where,levels,dose=measured(k)
    U=G[:,:,:,0][...,PEAK,:]
    h=data(k);y=labels(k);p=y[...,1,:];q=base(h)
    d=dict(raw=q.max(-2),sampled=y[...,0,:].max(-2),oracle=p.max(-2),no_last=p[...,:24,:].max(-2),
      fix_early=np.maximum(p[...,:24,:].max(-2),q[...,24,:]),fix_last=np.maximum(q[...,:24,:].max(-2),p[...,24,:]))
    M={s:stats(t,None,y)for s,t in d.items()}
    r,b=comparison(M,splits(k,len(h)),"raw",66240)
    export(out/"records.csv",r);export(out/"records_pairs.csv",b)
    rows=[];pairs=[]
    for c in ("analytic","yb_joint","event","hard"):
        m=dict(z=x[...,30:43],W=K[...,30:43,:])if c=="analytic"else read(k,c)
        measures={s:per(t,m,P,U,where,levels,V)for s,t in d.items()}
        r,b=comparison(measures,splits(k,len(h)),"raw",66242)
        rows.extend(dict(model=c,**t)for t in r);pairs.extend(dict(model=c,**t)for t in b)
    export(out/"effect.csv",rows);export(out/"effect_pairs.csv",pairs)
    result(dict(n=len(h),split=k,rows=len(rows),same=len(pairs)))
def plan():
    f=SIG+("mx_yfgrade.py","mx_yforacle.py","mx_yfpredict.py","mx_ydgrade.py","mx_ybgrade.py","mx_yafactor.py",DIR/"ydgrade/summary/done.json",
            DIR/"ybpredict/joint/done.json",DIR/"ydpredict/event/done.json",DIR/"ydpredict/hard/done.json")
    q={}
    for k in ("cal","dev"):
        a=tuple(DIR/"wameasure"/token(k,j,0)/"done.json"for j in range(GROUP[k][1]))
        b=tuple(DIR/"yaports"/key(k,j)/"done.json"for j in range(0,GROUP[k][1],4))
        q[k]=Task("mx_yforacle.py",(k,),files=tuple(p for p in f if "yffit/summary"not in str(p))+a+b+sources(k,True)+field_sources(k)+(DIR/"wabase"/k/"done.json",))
    q["summary"]=Task("mx_yforacle.py",("summary",),tuple(q));return q
if __name__=="__main__":
    out=Path(os.environ["MX_OUT"])
    if sys.argv[1]=="summary":
        x=[json.loads((dep(k)/"result.json").read_text())for k in ("cal","dev")]
        result(dict(n=sum(t["n"]for t in x),rows=sum(t["rows"]for t in x),same=sum(t["same"]for t in x)))
    else:work0(sys.argv[1],out)
