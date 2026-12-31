"""Open the diagnostic bank after all legal forecasts are sealed. Distributional unit is the parent."""
from mx_ybpredict import *
from mx_yafactor import scope,av,SCALES,fields,actual,comparison,splits
from wa_fields import length
from mx_yaports import token
from qx_stats import export
CURRENT={"force":(0,), "position":(1,2),"current":tuple(range(3,9)), "shaft":tuple(range(9,15)),
        "ipeak":tuple(range(31,37)),"tpeak":tuple(range(37,43)), "encoder":tuple(range(49,55)),"ammeter":tuple(range(55,61))}
def unit_row(x):return x/np.maximum(1.e-9,length(x)[...,None])
def wave(y,target,W,T):
    z={}
    for name,ix in CURRENT.items():
        s=1. if name=="position"else 1.e3
        a=np.take(W,ix,axis=-2).astype(float)
        b=np.take(T,ix,axis=-2).astype(float)
        gap=a-b
        z[name+"_error"]=np.sqrt(av(gap**2))*s*SCALES[0]
        z[name+"_reference"]=np.sqrt(av(b*b))*s*SCALES[0]
        z[name+"_base"]=np.sqrt(av((np.take(y,ix,axis=-1)-np.take(target,ix,axis=-1))**2))*s
        z[name+"_cross"]=np.sqrt(av((gap[:,0]-gap[:,1])**2))*s*SCALES[0]
    return z
def risks(x,truth,P):
    s=scope(x,truth,P)
    pred=(x@P[...,:6])[...,6:,:].max(-2)>1.e-7
    y=(truth@P[...,:6])[...,6:,:].max(-2)>1.e-7
    s.update(missed=av(~pred&y),alarm=av(pred&~y),free=av(~pred),initial=av(y))
    for name,ix in (("force",slice(0,2)),("rms",slice(6,18)),("peak",slice(18,30)),("T1",slice(12,13))):
        a=x[...,ix,:];b=truth[...,ix,:]
        change=lambda z:z[:,1]-z[:,0]
        e=change(a)-change(b)
        s[name+"_mechanism"]=np.sqrt(av(e*e))*SCALES[0]*1000.
        s[name+"_rms"]=np.sqrt(av((a-b)**2))*SCALES[0]*1000.
    return s
def truth(k):
    n=GROUP[k][1]
    ref=np.stack([actual(k,i,0)[...,12:]for i in range(n)])
    W=[];G=[];v=[];d=[];X=[];K=[]
    for t,j in blocks():
        if k!=t:continue
        a,b=arrays(k,j);X.append(a);K.append(b)
        with np.load(verify(DIR/"yadirect"/key(k,j))/"observed.npz")as p:d.append(p["gradients"][:,:,0])
        for i in range(j,j+N,4):
            with np.load(verify(DIR/"yaports"/key(k,i))/"response.npz")as p:
                G.append(p["G"]);W.append(np.moveaxis(p["W"][:,:,:,0],3,-1));sens=p["sensors"]
            h=np.stack([actual(k,index,0,True)[2]for index in range(i,i+4)])
            v.append(np.concatenate((h,sens),-1))
    f=fields(k)
    A=f["L"][:,:,12:]@f["probe"].swapaxes(-1,-2).astype(float)
    P=(A*SCALES[0]/np.maximum(abs(A).max(-2,keepdims=True),1.e-12))[:,:,None]
    return (ref,*[np.concatenate(a)for a in (G,W,v,d,X,K)],P)
def outputs(out,k):
    Y,G,W,V,g,x0,K,P=truth(k)
    z=[{}for _ in range(6)];n=len(Y)
    def evaluate(i,name,value,truth):
        z[i][name]=risks(np.broadcast_to(value[:,:,None],truth.shape),truth,P)
    def allof(name,D,z0,W0):
        for a in range(2):evaluate(a,name,D,G[:,:,:,a])
        z[5][name]=wave(z0[:,:,None],V,W0[:,:,None],W)
    allof("analytic",g,x0,K)
    for name in ("physics","joint","recurrent","classic"):
        with np.load(verify(DIR/"wypredict"/name)/(k+".npz"))as p:
            for i in range(2,5):evaluate(i,"old_"+name,p["G"][...,12:],Y)
    for method in KINDS:
        with np.load(verify(DIR/"ybpredict"/method)/(k+".npz"))as v:
            G0=v["G"].astype(float);u=v["W"];lvl=v["z"]
            allof(method,G0[...,:48],lvl,u)
            for a in range(1,4):evaluate(a+1,method,G0[...,48*a:48*(a+1)],Y)
    tabs=[];pairs=[];rates=[]
    for j,f in enumerate(("wire","large","physical_ref","neural_ref","recurrent_ref","waves")):
        r,b=comparison(z[j],splits(k,n),"joint",65533+j)
        for row in r:
            if j<5:
                p=row["initial"];free=row["free"]
                def divide(x,y):return x/y if y>1.e-9 else ""
                rates.append(dict(path=f,split=k,**{a:row[a]for a in ("group","method","n","joint","missed","alarm","free","initial")},
                       risk_if_free=divide(row["missed"],free),miss=divide(row["missed"],p),false_alarm=divide(row["alarm"],1.-p)))
        tab="waves"if j==5 else "errors"
        tabs.extend(dict(tab=tab,path=f,split=k,**v)for v in r)
        pairs.extend(dict(tab=tab,path=f,split=k,**v)for v in b)
    for tab in ("errors","waves"):
        export(out/(tab+".csv"),[q for q in tabs if q["tab"]==tab])
    export(out/"risk.csv",rates)
    for stage in ("wire","large","physical_ref","neural_ref","recurrent_ref","waves"):
        export(out/(stage+"_pairs.csv"),[q for q in pairs if q["path"]==stage])
    result(dict(split=k,n=n,forecasts=len(tabs),pairs=len(pairs),rates=len(rates)))
def plan():
    f=F0+("mx_ybgrade.py","mx_yafactor.py","wa_metrics.py",DIR/"ybpredict/summary/done.json",
        DIR/"wypredict/classic/done.json",DIR/"wypredict/physics/done.json")+tuple(DIR/"ybpredict"/m/"done.json"for m in KINDS)
    q={}
    for k in SPLITS:
        z=tuple(DIR/"yaports"/key(k,i)/"done.json"for i in range(0,GROUP[k][1],4))
        p=tuple(DIR/"wameasure"/token(k,i,0)/"done.json"for i in range(GROUP[k][1]))
        q[k]=Task("mx_ybgrade.py",(k,),files=f+z+p+sources(k)+(DIR/"wabase"/k/"done.json",))
    q["summary"]=Task("mx_ybgrade.py",("summary",),tuple(q));return q
if __name__=="__main__":
    out=Path(os.environ["MX_OUT"])
    if sys.argv[1]=="summary":
        q=[json.loads((dep(k)/"result.json").read_text())for k in SPLITS]
        result({a:sum(x[a]for x in q)for a in ("n","forecasts","pairs","rates")})
    else:outputs(out,sys.argv[1])
