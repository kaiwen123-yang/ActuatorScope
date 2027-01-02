"""Compare observable-state estimates and paired responses without pooling adjacent frames as subjects."""
from mx_tbfit import (METHODS,SEEDS,FILES,DIR,TOP,Task,result,verify,dep,export,paths,models,
                      data,targets,groups,key,anchor,Path,os,sys,json,np,torch)
from mx_vbfit import models as previous, infer, receipt
from mx_vbcheck import PHASES
NAMES=("prior","gru","paired",*METHODS)
SLOTS={"force_mN":53,"speed_mrad_s":slice(54,60),"torque_mNm":slice(60,66),"J1_mNm":60,
       "J1_peak_mNm":73,"J1_rms_mNm":85,"J6_rms_mA":84,"maxI_mA":slice(67,73),"maxT_mNm":slice(73,79)}
SPLITS=("cal","dev")
def get(k):
    if k=="prior":return None
    if k in ("gru","paired"):return previous(k)
    return models(k)
def estimate(x,b):
    if b is None:return anchor(x)
    u=x.reshape(-1,64,178)
    y=np.concatenate([infer(u[j:j+48],b)[0]for j in range(0,len(u),48)])
    return y.reshape((*x.shape[:-1],91))
def test(x,b):
    a=x[:2].reshape(-1,64,178).copy()
    v=estimate(a,b)
    err=[]
    for k in (4,18,24,32,38):
        z=a.copy();z[:,k+1:]=0.
        err.append(float(abs(estimate(z,b)[:,:k+1]-v[:,:k+1]).max()))
    return max(err)
def contrast(e):
    d=e[:,:,1:]-e[:,:,:1]
    return dict(state=e,mechanism=e[:,1]-e[:,0],action=d,interaction=d[:,1]-d[:,0])
def metric(e,lo,hi):
    z=e[...,lo:hi,:]
    return {k:1000.*np.abs(z[...,c]).reshape(len(z),-1).mean(1)for k,c in SLOTS.items()}
def score(pred,y):
    out={}
    for typ,e in contrast(pred-y).items():
        for phase,(lo,hi) in PHASES.items():
            if typ!="state" and phase not in ("all","plan","update"):continue
            out[(typ,phase)]=metric(e,lo,hi)
    return out
def bracket(x,draw):
    return np.quantile(x[draw].mean(1),[.025,.975])
def rows(tbl,group,index,ref="paired",seed=81622):
    draw=np.random.default_rng(seed).integers(len(index),size=(5000,len(index)))
    report=[];pairs=[]
    for name,record in tbl.items():
        for (type_,phase),v in record.items():
            values={k:x[index].mean() for k,x in v.items()}
            report.append(dict(group=group,method=name,kind=type_,phase=phase,n=len(index),**values))
            if phase not in ("plan","update","all"):continue
            for base in [ref]+({"filtered":["filtered_main","difference"],"difference":["coupled"],"coupled":["anchored"],
                                "anchored":["plain"]}.get(name,[])if name in METHODS else []):
                if name==base or base not in tbl:continue
                for key in ("force_mN","speed_mrad_s","torque_mNm","J1_mNm","J1_peak_mNm","J1_rms_mNm"):
                    a=(tbl[base][type_,phase][key]-v[key])[index]
                    lo,hi=bracket(a,draw)
                    pairs.append(dict(group=group,kind=type_,phase=phase,base=base,method=name,metric=key,n=len(a),
                                      lower_error=int((a>0).sum()),higher_error=int((a<0).sum()),gain=a.mean(),lo=lo,hi=hi))
    return report,pairs
def run(s,out):
    d=data(s);x=d["x"];y=targets(d)
    info={};preds=[];gap=0.;diff=0.
    for k in NAMES:
        bank=get(k)
        gap=max(gap,test(x,bank))
        a=estimate(x,bank);assert np.isfinite(a).all()
        diff=max(diff,float(abs(a[:,1,:,:20]-a[:,0,:,:20]).max()))
        info[k]=score(a,y)
        preds.append(a[:,:,:,np.array([18,24,32,38]),53:66].astype("f"))
    assert max(gap,diff)<1.e-5
    np.savez(out/"decisions.npz",pred=np.stack(preds),target=y[:,:,:,np.array([18,24,32,38]),53:66])
    scores=[];paired=[]
    for group,idx in ([("cal",np.arange(len(y)))]if s=="cal"else[("seen",np.where(np.arange(len(y))%4<2)[0]),
                  ("unseen",np.where(np.arange(len(y))%4>=2)[0])]):
        a,b=rows(info,group,idx);scores.extend(a);paired.extend(b)
    export(out/"metrics.csv",scores);export(out/"pairs.csv",paired)
    result(dict(split=s,n=len(y),models=len(NAMES),causal=gap,equal=diff,metrics=len(scores),comparisons=len(paired)))
def plan():
    f=FILES+("mx_tbcheck.py","mx_vbcheck.py",DIR/"tbfit/summary/done.json",
             *(p/"done.json"for k in METHODS for p in paths(k)),*(p for k in ("gru","paired")for p in receipt(k)))
    return {s:Task("mx_tbcheck.py",(s,),files=f+tuple(DIR/"vbdata"/key(s,i)/"done.json"for q,i in groups()if q==s))for s in SPLITS}
if __name__=="__main__":
    torch.set_num_threads(1)
    run(sys.argv[1],Path(os.environ["MX_OUT"]))
