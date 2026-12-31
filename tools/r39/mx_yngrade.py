"""Parent-level held errors for the projected motor-risk matrix. No full control claims here."""
from mx_ynpredict import *
from wa_metrics import comparison,fields,splits
from scipy.stats import rankdata
def tr(x):return np.trace(x,axis1=-1,axis2=-2)
def energy(A,u):
    return ((A@u)*u).sum(-2)
def order(x):
    z=rankdata(np.round(x,14),axis=-1)
    centered=z-z.mean(-1,keepdims=True)
    return centered/np.maximum(length(centered)[...,None],1.e-12)
def stats0(Q,Y,V):
    D=Q-Y
    n=len(Q);avg=lambda z:z.reshape(n,-1).mean(1)
    unit=lambda a:a/np.maximum(1.e-12,tr(a)[...,None,None])
    out=dict(trace=avg(tr(Q)),reference=avg(tr(Y)),trace_error=avg(abs(tr(D))),frobenius=avg(length(D.reshape(n,2,-1))),
        sphere=avg(np.sqrt((2.*(D*D).sum((-2,-1))+tr(D)**2)/(48*50))),
        shape=avg(length((unit(Q)-unit(Y)).reshape(n,2,-1))),
        paired=length((D[:,0]-D[:,1]).reshape(n,-1)))
    a,b=energy(Q,V),energy(Y,V)
    for key,x,y in (("all",a,b),("first",a[...,:6],b[...,:6]),("extra",a[...,6:],b[...,6:])):
        tied=abs(x-x.min(-1,keepdims=True))<=1.e-14
        picked=(y*tied).sum(-1)/tied.sum(-1)
        out[key+"_mae"]=avg(abs(x-y));out[key+"_miss"]=avg(np.maximum(0.,y-x))
        out[key+"_rankloss"]=avg(1.-(order(x)*order(y)).sum(-1))
        out[key+"_regret"]=avg(picked-y.min(-1))
    return out
def run(k,out):
    d=load_data(k);Y=load_data(k,True)
    prior=fields(k)
    V=(prior["L"][:,:,12:]@prior["probe"].swapaxes(-1,-2).astype(float))/d["scale"][...,None]
    V/=np.maximum(1.e-12,length(V.swapaxes(-1,-2))[...,None,:])
    X={}
    for t in (*KINDS,"references"):
        with np.load(verify(DIR/"ynpredict"/t)/(k+".npz"))as q:X.update(dict(q))
    assert set(X)==set(methods())
    rows=[];pairs=[]
    for key,M in Y.items():
        x={a:stats0(v,M,V)for a,v in X.items()}
        a,b=comparison(x,splits(k,len(M)),"joint",67296)
        rows.extend(dict(target=key,**v)for v in a)
        pairs.extend(dict(target=key,**v)for v in b)
    export(out/"metrics.csv",rows);export(out/"pairs.csv",pairs)
    result(dict(split=k,n=len(V),methods=len(X),rows=len(rows),pairs=len(pairs)))
def plan():
    f=F0+("mx_yngrade.py","wa_metrics.py","wa_fields.py",DIR/"ynpredict/summary/done.json")
    f+=tuple(DIR/"ynpredict"/x/"done.json"for x in (*KINDS,"references"))
    q={k:Task("mx_yngrade.py",(k,),files=f+(DIR/"ynbasis"/k/"done.json",DIR/"wabase"/k/"done.json"))for k in SPLITS}
    q["summary"]=Task("mx_yngrade.py",("summary",),tuple(q));return q
if __name__=="__main__":
    out=Path(os.environ["MX_OUT"])
    if sys.argv[1]=="summary":
        q=[json.loads((dep(t)/"result.json").read_text())for t in SPLITS]
        result(dict(n=sum(v["n"]for v in q),rows=sum(v["rows"]for v in q),pairs=sum(v["pairs"]for v in q)))
    else:run(sys.argv[1],out)
