"""Check alignment sensitivity after locking all joint fields. No retraining or decision adaptation."""
from mx_wagrade import GF,GROUPS,fields,loadall,measured,goals,comparison,splits
from mx_flow import Task,result,dep,DIR
from wa_fields import parts
from qx_stats import export
from pathlib import Path
import csv,numpy as np,json,os,sys
def variogram(a,y,V):
    # Forecast: n,g,k,r,48. Evaluate only the 24 motor rows in normalization units.
    n=len(y)
    def project(q,sel):
        return (q[sel,:,:,6:]@V[sel,:,None].swapaxes(-1,-2)).transpose(0,1,4,2,3)
    def value(q,i,j):
        return np.sqrt(abs(q[...,i]-q[...,j]))
    ii,jj=np.triu_indices(24,1)
    same=ii%6==jj%6
    def batch(sel):
        p=project(a,sel);t=project(y,sel)
        g=value(p,ii,jj).mean(-2,keepdims=True)
        truth=value(t,ii,jj)
        delta=(truth-g)**2
        return np.stack([q.reshape(len(p),-1).mean(-1)for q in (delta,delta[:,:,:6],
              delta[:,:,6:],delta[:,:,:6,:,same],delta[:,:,:6,:,~same])],1)
    z=np.vstack([batch(slice(i,i+6))for i in range(0,n,6)])
    return dict(zip(("all","descent","other","within_axis","across_axis"),z.T))
def test(part,out):
    d=fields(part);q=loadall(part,d)
    Y=goals(measured(part),d["L"])
    V=d["probe"].astype(float)
    keys=("prior","mix","shuffled","joint","single","marginal","recurrent","nocross")
    m={k:variogram(q[k],Y,V)for k in keys}
    reverse=variogram(q["joint"][:,:,::-1],Y,V)
    gap=max(float(abs(reverse[k]-m["joint"][k]).max())for k in reverse)
    assert gap<1.e-9
    means,pairs=comparison(m,splits(part,len(Y)),rng_seed=62966)
    export(out/"quality.csv",means);export(out/"effects.csv",pairs)
    result(dict(n=len(Y),symmetry=gap,number=len(keys)))
def close(out):
    for name in ("quality","effects"):
        allrows=[]
        for k in GROUPS:
            with open(dep(k)/(name+".csv"))as f:allrows.extend(dict(part=k,**r)for r in csv.DictReader(f))
        export(out/(name+".csv"),allrows)
    values=[json.loads((dep(k)/"result.json").read_text())for k in GROUPS]
    result(dict(n=sum(v["n"]for v in values),power=.5,pairs=276,sameaxis=36,across=240,maxgap=max(v["symmetry"]for v in values)))
def plan():
    q={k:Task("mx_wvverify.py",(k,),files=GF+parts(k)+("mx_wagrade.py",))for k in GROUPS}
    q["summary"]=Task("mx_wvverify.py",("summary",),tuple(q))
    return q
if __name__=="__main__":
    out=Path(os.environ["MX_OUT"])
    if sys.argv[1]=="summary":close(out)
    else:test(sys.argv[1],out)
