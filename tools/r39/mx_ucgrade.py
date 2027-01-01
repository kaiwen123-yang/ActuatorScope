"""Conditional effects at matched acceptance on held-out transmission families."""
from mx_ucnet import *
from itertools import product
TEST=("sim","native",*TRAIN)
def plan():
    f=UF+("mx_ucgrade.py",*receipts(),DIR/"ucnet/summary/done.json",*(package(g,j)/"done.json"for g in GRAPHS for j in range(144)if j%4>=2))
    return {"summary":Task("mx_ucgrade.py",files=f)}
def grade(out):
    setup(72150);d=get([j for j in range(144)if j%4>=2])
    X,w=features(d);b=d["true"][:,0];target=d["true"][:,1]-b
    P=d["pred"].mean(2)
    q={"sim":dict(delta=P[:,1]-P[:,0]),"native":dict(delta=d["high"][:,1]-d["high"][:,0])}
    for k in TRAIN:
        parts=[predict(bank(k),X[i:i+512],w[i:i+512])for i in range(0,len(X),512)]
        q[k]={f:np.concatenate([a[f]for a in parts])for f in parts[0]}
    severity=target[:,6:]>1.e-7+.05*b[:,6:]
    up=target[:,6:]>1.e-7;risk=up.any(-1);high=severity.any(-1)
    metrics=[];matched=[]
    for panel,mask in (("early",d["stage"]==0),("late",d["stage"]==1),("both",d["stage"]>=0)):
        for typ in (1,2,3,4,5):
            I=np.flatnonzero(mask&(d["role"]==typ))
            if len(I)<8:continue
            for k,v in q.items():
                predictions=v["delta"];delta=predictions[I]-target[I]
                base=d["high"][:,0,6:]
                if "prob"in v:
                    score=v["prob"][I,6:,2].max(-1)
                    brier=float(np.mean((v["prob"][I,6:,2]-severity[I])**2))
                    bad=float(np.mean((v["prob"][I,6:,0]-up[I])**2))
                else:
                    score=(predictions[I,6:]/np.maximum(abs(base[I]),1.e-5)).max(-1);brier=bad=""
                metrics.append(dict(panel=panel,role=TYPES[typ],method=k,n=len(I),parents=len(set(d["subject"][I])),
                  force_mN=1000.*abs(delta[:,:2]).mean(),current_mA=1000.*abs(delta[:,np.r_[6:12,18:24]]).mean(),
                  torque_mNm=1000.*abs(delta[:,np.r_[12:18,24:30]]).mean(),high=int(high[I].sum()),raised=int(risk[I].sum()),
                  sign=float(np.mean((predictions[I,6:]>1.e-7)!=up[I])),brier=bad,brier5=brier))
                # A stable, independent tie-breaker. Labels and policy outcomes are never consulted.
                order=I[np.lexsort((np.random.default_rng(72177).random(len(I)),score))]
                for f in (.1,.25,.5,.75,1.):
                    z=order[:max(1,int(f*len(I)))]
                    matched.append(dict(panel=panel,role=TYPES[typ],method=k,fraction=f,n=len(I),accepted=len(z),high=int(high[z].sum()),
                     raised=int(risk[z].sum()),slide_mN=-1000.*target[z,1].mean(),equal_parent_count=len(set(d["subject"][z]))))
    export(out/"errors.csv",metrics);export(out/"accept.csv",matched)
    result(dict(total=len(X),parents=len(set(d["subject"])),train_overlap=int((d["subject"]%4<2).sum())))
if __name__=="__main__":grade(Path(os.environ["MX_OUT"]))
