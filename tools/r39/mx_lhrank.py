"""Test whether ranking pairs within one actuator, one metric and one past improves action discrimination."""
from lh_risk import *
from mx_flow import verify_graph,Task,result,dep
from mx_lhrisk import STEPS_U
from pathlib import Path
import json,os,sys
KEYS=("rank","both","local_rank")
class PairRise(Rise):
    def __init__(self,k):
        super().__init__("relative"if k=="local_rank"else"aware")
        self.mode=k
    def loss(self,c,b,x,p,cls,label,valid):
        rows,net=self(c,b,x,p)
        truth=cls.long()
        up=truth==2
        logit=rows[...,2]-torch.logsumexp(rows[...,:2],-1)
        yes=up&(valid[:,:,None]>0)
        no=(~up)&(valid[:,:,None]>0)
        pairs=yes[:,:,None,:]&no[:,None,:,:]
        loss=nn.functional.softplus(logit[:,None,:,:]-logit[:,:,None,:])
        count=pairs.sum((1,2));ok=count>0
        q=(loss*pairs).sum((1,2))/count.clamp_min(1)
        rank=(q*ok).sum()/ok.sum().clamp_min(1)
        ce=nn.functional.softplus(torch.where(up,-logit,logit))
        calibration=(ce*valid[:,:,None]).sum()/(valid.sum()*24.)
        hit=nn.functional.binary_cross_entropy_with_logits(net,label,reduction="none")
        auxiliary=(hit*valid[:,:,None]).sum()/(valid.sum()*5.)
        return rank+(.65 if self.mode=="both"else .15)*calibration+.10*auxiliary
def fit_one(k,s,out):
    setup(s)
    d=legal("fit");q=signals(d);params=make_std(q);y=observed("fit")
    cls,h=target(y);net=PairRise(k)
    curve=optimize(net,(*normalize(q,params),cls,h,(d["gain"]>0.).astype("f")),STEPS_U,20,s)
    save(out/"stats.npz",**params);save(out/"curve.npz",trace=curve)
    torch.save(net.cpu().eval().state_dict(),out/"state.pt")
    result(dict(key=k,seed=s,steps=len(curve)))
def reload(k,s):
    if k not in KEYS:return load_rise(k,s)
    p=verify(DIR/"lhrank"/task(k,s));net=PairRise(k)
    net.load_state_dict(torch.load(p/"state.pt",map_location="cpu",weights_only=True))
    return net.eval(),dict(np.load(p/"stats.npz"))
def predict(k,out):
    setup(44100);group=[reload(k,s)for s in SEEDS]
    for section in ("cal","check"):
        d=legal(section);a=signals(d)
        z=np.mean([risk(a,*m)[0][...,-1]for m in group],axis=0)
        save(out/(section+".npz"),score=z)
    result(dict(name=k))
ALLN=("aware","relative",*KEYS)
def calibrate(out):
    y=observed("cal");mask=legal("cal")["gain"]>0.
    truth=y[...,16:]-y[:,:1,16:]
    positive=truth>DRY
    thresholds={}
    for k in ALLN:
        q=np.load(dep(k)/"cal.npz")["score"]
        thresholds[k]=np.array([np.quantile(q[...,j][mask&~positive[...,j]],.80,method="higher")for j in range(24)])
    save(out/"cut.npz",**thresholds);result(dict(n=len(y),fp_target=.2))
def rates(v,truth,mask,cut):
    pos=(truth>DRY)&mask[...,None];neg=(truth<=DRY)&mask[...,None]
    comp=pos[:,:,None,:]&neg[:,None,:,:]
    diff=v[:,:,None,:]-v[:,None,:,:]
    count=comp.sum((1,2))
    credit=(((diff>0)+.5*(diff==0))*comp).sum((1,2))/count.clip(1)
    denom=(count>0).sum(1)
    avg=credit.sum(1)/denom.clip(1)
    fp=((v>cut)&neg).sum((1,2))/neg.sum((1,2)).clip(1)
    fn=((v<=cut)&pos).sum((1,2))/pos.sum((1,2)).clip(1)
    return np.stack((avg,fn,fp,denom),-1)
def grade(out):
    y=observed("check");mask=legal("check")["gain"]>0.
    truth=y[...,16:]-y[:,:1,16:];rows=[];tests=[];pairs=[];u={}
    for k in ALLN:
        pred=np.load(dep(k)/"check.npz")["score"]
        cut=np.load(dep("cut")/"cut.npz")[k]
        r=rates(pred,truth,mask,cut);u[k]=r
        for label,ix in (("all",np.arange(72)),("unseen",np.flatnonzero(np.arange(72)%4>=2))):
            a=r[ix];ok=a[:,3]>0
            rows.append(dict(group=label,method=k,n=len(ix),parents_ranked=int(ok.sum()),auc=a[ok,0].mean(),miss=a[:,1].mean(),alarm=a[:,2].mean()))
    for k in KEYS:
        for ref in ALLN[:2]:
            for j,label in enumerate(("auc","miss","alarm")):
                d=(u[k]-u[ref])[:,j]
                if j==0:d=d[u[k][:,3]>0]
                tests.append((dict(method=k,reference=ref,metric=label),d))
    for r,d in tests:
        h=student.ppf(1.-.025/len(tests),len(d)-1)*d.std(ddof=1)/np.sqrt(len(d))
        pairs.append(dict(**r,n=len(d),delta=d.mean(),lo=d.mean()-h,hi=d.mean()+h))
    export(out/"scores.csv",rows);export(out/"pairs.csv",pairs)
    result(dict(root=4040013,methods=ALLN,steps=STEPS_U,tests=len(tests),seeds=SEEDS))
def plan():
    verify_graph("lhroc",True)
    files=RISK_FILES+("mx_lhrisk.py","mx_lhroc.py",DIR/"lhroc/summary/done.json",DIR/"lhrisk/summary/done.json")
    jobs={task(k,s):Task("mx_lhrank.py",("fit",k,s),files=files,gpu=2000)for s in SEEDS for k in KEYS}
    for k in ALLN:jobs[k]=Task("mx_lhrank.py",("predict",k),tuple(task(k,s)for s in SEEDS)if k in KEYS else ())
    jobs["cut"]=Task("mx_lhrank.py",("cut",),tuple(ALLN))
    jobs["summary"]=Task("mx_lhrank.py",("summary",),tuple(jobs))
    return jobs
if __name__=="__main__":
    key=sys.argv[1];out=Path(os.environ["MX_OUT"])
    if key=="fit":fit_one(sys.argv[2],int(sys.argv[3]),out)
    elif key=="predict":predict(sys.argv[2],out)
    elif key=="cut":calibrate(out)
    else:grade(out)
