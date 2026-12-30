"""Independent calibration and held-development risk tests on physically screened candidates."""
from lh_risk import *
from mx_flow import dep,Task,result,verify_graph
import json,os,sys
from pathlib import Path
from scipy.stats import t as student
STEPS_U=1280
def fit(k,s,out):
    net,spec,loss=train(k,s,STEPS_U)
    torch.save(net.state_dict(),out/"state.pt")
    save(out/"stats.npz",**spec);save(out/"loss.npz",values=loss)
    result(dict(method=k,seed=s,n=288,steps=len(loss),params=sum(p.numel()for p in net.parameters())))
def predict(k,out):
    setup(44100)
    for part in ("cal","check"):
        d=legal(part);a=signals(d);z=[]
        for s in SEEDS:
            net,spec=load_rise(k,s);p,h=risk(a,net,spec)
            p1,h1=risk(tuple(q[:2]for q in a),net,spec)
            np.testing.assert_allclose(p[:2],p1,atol=1.e-5)
            np.testing.assert_allclose(h[:2],h1,atol=1.e-5)
            z.append((p,h))
        u,v=map(np.stack,zip(*z))
        save(out/(part+".npz"),probability=u,score=v)
    result(dict(method=k,seeds=SEEDS))
def counts(y,p,valid):
    ok=valid
    yp=y>DRY;yn=y<-DRY;up=p>0
    return dict(points=int(ok.sum()),increase=int((ok&yp).sum()),decrease=int((ok&yn).sum()),
         unchanged=int((ok&~yp&~yn).sum()),misses=int((ok&yp&~up).sum()),
         alarms=int((ok&~yp&up).sum()),correct=int((ok&(yp&up|yn&(p<0)|(~yp&~yn)&(p==0))).sum()),
         missed_size=float(np.sum(np.maximum(y,0.)*ok*~up)/max(1,np.sum(np.maximum(y,0.)*ok>0))))
def hit_rates(y,p,mask):
    actual=y>DRY;hit=p>0
    sm=lambda x:x.sum((-2,-1))
    miss=sm(mask&actual&~hit)/sm(mask&actual).clip(1)
    false=sm(mask&~actual&hit)/sm(mask&~actual).clip(1)
    return np.column_stack((miss,false,.5*(miss+false)))
def calibrate(out):
    truth=observed("cal");y=truth[:,1:,16:]-truth[:,:1,16:]
    mask=np.broadcast_to(legal("cal")["gain"][:,1:,None]>0.,y.shape)
    rows=[]
    for k in KINDS:
        p=np.load(dep(k)/"cal.npz")["probability"][:,:,1:,:,-1].mean(0)
        cut=np.linspace(.01,.99,99)
        scores=np.array([hit_rates(y,p>c,mask).mean(0)for c in cut])
        for role in ("balanced","ten","twenty"):
            if role=="balanced":j=np.argmin(scores[:,2])
            else:
                valid=np.flatnonzero(scores[:,1]<=dict(ten=.10,twenty=.20)[role])
                j=valid[0]if len(valid)else len(cut)-1
            rows.append(dict(method=k,rule=role,threshold=float(cut[j]),miss=float(scores[j,0]),alarm=float(scores[j,1])))
    result(dict(rules=rows,n=len(y)))
def grade(out):
    y=observed("check");truth=y[:,1:,16:]-y[:,:1,16:]
    valid=np.broadcast_to(legal("check")["gain"][:,1:,None]>0.,truth.shape)
    rules=json.loads((dep("calibrate")/"result.json").read_text())["rules"]
    estimates={}
    for key in ("physics","kv_late","policy_signed","policy_independent"):
        p=np.load(verify(DIR/"lhscore"/key)/"proposals.npz")["diff"][:, :,0,1:,4:28].mean(0)
        estimates[key]=1*(p>DRY)-1*(p<-DRY)
    for k in KINDS:
        prob=np.load(dep(k)/"check.npz")["probability"][:,:,1:].mean(0)
        estimates[k+"_max"]=prob.argmax(-1)-1
        for spec in rules:
            if spec["method"]==k:
                estimates[k+"_"+spec["rule"]]=np.where(prob[...,-1]>spec["threshold"],1,prob[...,:2].argmax(-1)-1)
    seeds=[];rows=[];by=[];tests=[];pairs=[]
    for group,ix in groups_for_risk():
        features={}
        for key,v in estimates.items():
            q=hit_rates(truth[ix],v[ix],valid[ix]);features[key]=q
            rows.append(dict(group=group,method=key,n=len(ix),miss=q[:,0].mean(),alarm=q[:,1].mean(),
                        balanced_accuracy=1.-q[:,2].mean(),**counts(truth[ix],v[ix],valid[ix])))
            for j in range(24):
                by.append(dict(group=group,method=key,axis=j%6+1,channel=("rms_A","rms_Nm","peak_A","peak_Nm")[j//6],
                              **counts(truth[ix,:,j],v[ix,:,j],valid[ix,:,j])))
        for method in ("aware_balanced","aware_ten","aware_twenty"):
            for ref in ("physics","kv_late","policy_signed","base_balanced","relative_balanced"):
                for j,key in enumerate(("miss","alarm","balanced_error")):
                    tests.append((dict(group=group,method=method,reference=ref,metric=key),(features[method]-features[ref])[:,j]))
    for row,d in tests:
        h=student.ppf(1.-.025/len(tests),len(d)-1)*d.std(ddof=1)/np.sqrt(len(d))
        pairs.append(dict(**row,n=len(d),delta=d.mean(),lo=d.mean()-h,hi=d.mean()+h,lower=int((d<0).sum())))
    for k,table in (("scores",rows),("axes",by),("pairs",pairs),("rules",rules)):export(out/(k+".csv"),table)
    result(dict(n=72,tests=len(tests),methods=list(estimates),seeds=SEEDS,steps=STEPS_U,active=int(valid[:,:,0].sum())))
def groups_for_risk():
    i=np.arange(72);return (("all",i),("unseen",i[i%4>=2]))
def plan():
    verify_graph("lhscore",True)
    jobs={task(k,s):Task("mx_lhrisk.py",("fit",k,s),files=RISK_FILES,gpu=2300)for s in SEEDS for k in KINDS}
    for k in KINDS:jobs[k]=Task("mx_lhrisk.py",("predict",k),tuple(task(k,s)for s in SEEDS))
    jobs["calibrate"]=Task("mx_lhrisk.py",("calibrate",),tuple(KINDS))
    jobs["summary"]=Task("mx_lhrisk.py",("summary",),tuple(jobs))
    return jobs
if __name__=="__main__":
    k=sys.argv[1];out=Path(os.environ["MX_OUT"])
    if k=="fit":fit(sys.argv[2],int(sys.argv[3]),out)
    elif k=="predict":predict(sys.argv[2],out)
    elif k=="calibrate":calibrate(out)
    else:grade(out)
