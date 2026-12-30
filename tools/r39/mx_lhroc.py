"""Calibrate each channel separately. Compare rankings within the same parent, same motor and same metric."""
from lh_risk import *
from scipy.stats import rankdata,t as student
import os,json,sys
from pathlib import Path
from mx_flow import Task,dep,verify_graph,result
METH=("physics","kv_late","policy_independent","policy_signed","base","relative","aware")
def prediction(part,name):
    if name in ("base","relative","aware"):
        v=np.load(verify(DIR/"lhrisk"/name)/(part+".npz"))["probability"][:,:,1:,:,-1]
        return v.mean(0)
    file="proposals"if part=="check"else"cal"
    v=np.load(verify(DIR/"lhscore"/name)/(file+".npz"))["diff"]
    return v[:,:,0,1:,4:28].mean(0)
def prepare(out):
    v=observed("cal");y=v[:,1:,16:]-v[:,:1,16:];use=legal("cal")["gain"][:,1:]>0
    table=[];thresholds={}
    for name in METH:
        a=prediction("cal",name)
        neg=[np.sort(a[...,j][use&(y[...,j]<=DRY)])for j in range(24)]
        cut=np.array([[np.quantile(q,1.-target,method="higher")for q in neg]for target in (.10,.20)])
        thresholds[name]=cut
        for k in range(2):
            for j in range(24):table.append(dict(method=name,target=(.10,.20)[k],channel=j,n=len(neg[j]),cut=cut[k,j]))
    save(out/"thresholds.npz",**thresholds)
    export(out/"cut.csv",table)
    result(dict(source=4040012,conditions=len(table)))
def grade(out):
    v=observed("check");delta=v[:,1:,16:]-v[:,:1,16:]
    use=legal("check")["gain"][:,1:]>0
    p=delta>DRY
    positive=use[:,:,None]&p;negative=use[:,:,None]&~p
    support=positive.sum(1)*negative.sum(1)
    table=[];byaxis=[];tests=[];pairs=[]
    cut=dict(np.load(dep("calibrate")/"thresholds.npz"))
    paired={}
    for name in METH:
        s=prediction("check",name)
        # Ties earn half credit. A parent cannot be ranked when all eligible actions agree.
        diff=s[:,:,None,:]-s[:,None,:,:]
        correct=(diff>0)+.5*(diff==0)
        good=(correct*(positive[:,:,None,:]&negative[:,None,:,:])).sum((1,2))
        au=good/support.clip(1);ok=support>0
        assert ok.any(1).all()
        auc=(au*ok).sum(1)/ok.sum(1)
        for k,target in enumerate((.10,.20)):
            alarm=s>cut[name][k]
            lost=~alarm&positive
            fp=alarm&negative
            rate=lambda x,y:x.sum((1,2))/y.sum((1,2)).clip(1)
            miss=rate(lost,positive);false=rate(fp,negative)
            mass=np.where(positive,delta,0.)
            metrics=np.column_stack((auc,miss,false,.5*(miss+false)))
            paired[name,k]=metrics
            for group,index in (("all",np.arange(len(v))),("unseen",np.flatnonzero(np.arange(len(v))%4>=2))):
                r=metrics[index]
                table.append(dict(method=name,target=target,group=group,n=len(r),auc=r[:,0].mean(),
                    eligible=int(ok[index].sum()),miss=r[:,1].mean(),alarm=r[:,2].mean(),balanced=1.-r[:,3].mean(),
                    actual=int(positive[index].sum()),missed=int(lost[index].sum()),other=int(negative[index].sum()),
                    false_count=int(fp[index].sum())))
            for j in range(24):
                b=ok[:,j]
                byaxis.append(dict(method=name,target=target,quantity=("rms_A","rms_Nm","peak_A","peak_Nm")[j//6],
                     axis=j%6+1,eligible=int(b.sum()),auc=float(au[b,j].mean())if b.any()else "",
                     increase=int(positive[...,j].sum()),missed=int(lost[...,j].sum()),
                     other=int(negative[...,j].sum()),alarms=int(fp[...,j].sum()),
                     missed_magnitude=float((mass[...,j]*lost[...,j]).sum()/max(1,positive[...,j].sum()))))
    for name in ("relative","aware"):
        for ref in ("physics","kv_late","policy_signed","base"):
            for k,t0 in enumerate((.10,.20)):
                for j,m in enumerate(("auc","miss","alarm","balanced_error")):
                    if j==0 and k==1:continue
                    tests.append((dict(method=name,reference=ref,target=t0 if j else "all",metric=m),
                                  (paired[name,k]-paired[ref,k])[:,j]))
    for r,d in tests:
        h=student.ppf(1.-.025/len(tests),len(d)-1)*d.std(ddof=1)/np.sqrt(len(d))
        pairs.append(dict(**r,n=len(d),delta=d.mean(),lo=d.mean()-h,hi=d.mean()+h,lower=int((d<0).sum())))
    export(out/"performance.csv",table);export(out/"axis.csv",byaxis);export(out/"pairs.csv",pairs)
    result(dict(root=4040013,n=len(v),tests=len(tests),eligible=int((support>0).sum()),total=int(support.size)))
def plan():
    verify_graph("lhrisk",True)
    return {"calibrate":Task("mx_lhroc.py",("calibrate",),files=RISK_FILES+("mx_lhrisk.py",DIR/"lhrisk/summary/done.json")),
         "summary":Task("mx_lhroc.py",("grade",),("calibrate",))}
if __name__=="__main__":
    out=Path(os.environ["MX_OUT"])
    if sys.argv[1]=="calibrate":prepare(out)
    else:grade(out)
