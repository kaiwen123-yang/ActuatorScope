"""Evaluate realized extra history, signal swap and causal transfer. Score levels only at k>=30."""
from mx_yjpredict import *
from mx_ybgrade import truth,risks
from mx_yafactor import comparison,splits,av
def report(k,out):
    _,G,W,V,g,x0,K,P=truth(k)
    n=len(V);z={};w={}
    def score(name,level,jacobian,m):
        q=risks(np.broadcast_to(jacobian,G[:,:,:,0].shape).astype(float),G[:,:,:,0],P)
        a={}
        error=level[:,:,:,5:]-V[:,:,:,5:]
        drift=m[:,:,:,6:]-W[:,:,:,6:,49:]
        for f,v in (("force",0),("current",slice(3,9)),("shaft",slice(9,15)),("Ipeak",slice(31,37)),
             ("Tpeak",slice(37,43)),("cmd",slice(43,49)),("q",slice(49,55)),("meter",slice(55,61))):
            a[f+"_level"]=np.sqrt(av(error[...,v]**2))*1.e3
        for f,d in (("q",slice(0,6)),("meter",slice(6,12))):
            a[f+"_rate"]=np.sqrt(av(drift[...,d,:]**2))*.03
        z[name]=q;w[name]=a
    score("analytic",x0[:,:,None],g[:,:,None],K[:,:,None,: ,49:])
    for kind in ("joint","recurrent"):
        with np.load(verify(DIR/"ybpredict"/kind)/(k+".npz"))as b:
            score("previous_"+kind,b["z"][:,:,None],b["G"][:,:,None,:,:48],b["W"][:,:,None,:,49:])
    for kind in KINDS:
        with np.load(verify(DIR/"yjpredict"/kind)/(k+".npz"))as v:
            a,b,c=v["z"],v["G"],v["M"]
            score(kind,a,b,c)
            if kind in ("three","five","one"):
                score(kind+"_exchange",a[:,:,::-1],b[:,:,::-1],c[:,:,::-1])
    for label,d in (("gradient",z),("waveform",w)):
        a,b=comparison(d,splits(k,n),"three",66701)
        export(out/(label+".csv"),a);export(out/(label+"_pairs.csv"),b)
    result(dict(split=k,n=n,methods=len(z)))
def plan():
    f=BASE+("mx_yjgrade.py","mx_ybgrade.py","mx_yafactor.py",DIR/"yjpredict/summary/done.json",
             DIR/"ybpredict/joint/done.json",DIR/"ybpredict/recurrent/done.json")
    f+=tuple(DIR/"yjpredict"/k/"done.json"for k in KINDS)
    d={}
    for k in SPLITS:
        p=tuple(DIR/"yaports"/key(k,j)/"done.json"for j in range(0,GROUP[k][1],4))
        q=tuple(DIR/"wameasure"/token(k,j,0)/"done.json"for j in range(GROUP[k][1]))
        d[k]=Task("mx_yjgrade.py",(k,),files=f+prefix(k)+p+q+(DIR/"wabase"/k/"done.json",))
    d["summary"]=Task("mx_yjgrade.py",("summary",),tuple(d));return d
if __name__=="__main__":
    out=Path(os.environ["MX_OUT"])
    if sys.argv[1]=="summary":
        x=[json.loads((dep(k)/"result.json").read_text())for k in SPLITS]
        result(dict(n=sum(v["n"]for v in x),methods=x[0]["methods"]))
    else:report(sys.argv[1],out)
