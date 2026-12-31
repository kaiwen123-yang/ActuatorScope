"""Recompute ensemble-independent command and response error projections."""
from mx_flow import Task,DIR,verify,result,dep
from qx_stats import export
from kv_learn import arrays,intervals,L_FILES
from mx_qyarena import GRID,key,name,FORE
from pathlib import Path
import numpy as np,os,sys,json
QUANT=(("command_mrad",43,49,1000.),("force_N",0,1,1.),("amp_A",3,9,1.),("shaft_Nm",9,15,1.))
def factors(pred,y,idx,measure):
    # action x time x channel. Pair distance identity includes both signs and the diagonal.
    _,j,k,scale=measure
    t=y[idx,:,j:k]*scale;p=pred[idx,:,j:k]*scale
    e=p-t;mean=e.mean(0)
    mse=(e*e).mean();common=(mean*mean).mean();unique=((e-mean)**2).mean()
    de=e[1:]-e[:1];dt=t[1:]-t[:1]
    pair=np.mean((e[:,None]-e[None])**2)
    return np.array([mse,common,unique,(de**2).mean(),(dt**2).mean(),np.sqrt((de**2).mean()),
                     abs(common+unique-mse),abs(pair-2*unique)])
def stats(rows,split,method,x,y,proposals):
    # Balanced weighting across parents and only then across their repeats.
    for setting,idx in proposals.items():
        for measure in QUANT:
            values=[];slots=[]
            for ix,a,b in zip(idx,x,y,strict=True):
                z=[factors(c,d,u,measure)for u,c,d in zip(ix,a,b,strict=True)if len(u)>1]
                if z:values.append(np.mean(z,0));slots.append(len(z))
            v=np.stack(values);a,b,c,d,t,p,g,h=v.mean(0)
            assert np.max(v[:,6:])<1.e-9
            rows.append(dict(split=split,method=method,subset=setting,quantity=measure[0],parents=len(v),
                    repeats=sum(slots),total=a,common=b,specific=c,fraction=b/a,delta_rmse=p,
                    delta_energy=d,effect_energy=t,zero_delta_ratio=np.sqrt(d/max(t,1.e-30)),
                    identity=v[:,6].max(),pair_identity=v[:,7].max()))
def fixed(n,r,ids):return [[list(ids)for _ in range(r)]for _ in range(n)]
def kv(part,out):
    a=arrays(part,"prefix",["virtual"]);b=arrays(part,"targets",["trace"])
    x=intervals(a["virtual"])[...,5:,:].astype(float);y=intervals(b["trace"])[...,25:,:].astype(float)
    assert y.shape==x.shape
    opt={k:fixed(len(x),2,ids)for k,ids in (("all",[0,1,2,3]),("symmetric",[0,1,2]),("short",[0,3]))}
    rows=[];stats(rows,part,"physical",x,y,opt)
    export(out/"span.csv",rows);result(dict(part=part,n=len(x)))
def qy(out):
    pred=[];actual=[];ids=[]
    for r,i in GRID:
        with np.load(verify(DIR/"qyarena"/key(r,i))/"sealed.npz")as v:
            pred.append(np.concatenate((v["wave"][i%6],v["command"][i%6]),-1))
        with np.load(verify(DIR/"qyarena"/name(r,i))/"truth.npz")as v:
            actual.append(np.concatenate((v["wave"],v["cmd"]),-1))
        with np.load(verify(DIR/"qymenu"/name(r,i))/"legal.npz")as v:
            ids.append([[0]+[k for k in range(1,8)if a[k]>0.]for a in v["gain"]for _ in range(4)])
    y=np.array(actual).reshape(144,12,8,39,49)
    opt={"old6":fixed(144,12,range(6)),"all8":fixed(144,12,range(8)),
          "scales":fixed(144,12,[0,1,6,7]),"active8":ids}
    rows=[];pred=np.stack(pred).astype(float)
    for m in ("physical","returning","auxiliary"):
        a=np.repeat(pred[:,:,FORE.index(m)],4,1)
        stats(rows,"QY",m,a,y,opt)
    ref=next(v for v in rows if v["method"]=="physical" and v["quantity"]=="command_mrad"and v["subset"]=="old6")
    assert abs(ref["fraction"]-.9998174867494858)<1.e-12
    export(out/"span.csv",rows);result(dict(n=144,ref=ref["fraction"],active=sum(len(t)-1 for v in ids for t in v)))
def plan():
    return {k:Task("mx_zkspan.py",(k,),files=L_FILES+("mx_qyarena.py","qx_stats.py",DIR/"qydecomp/split/done.json"))for k in ("fit","check","QY")}
if __name__=="__main__":
    p=Path(os.environ["MX_OUT"]);k=sys.argv[1]
    if k=="QY":qy(p)
    else:kv(k,p)
