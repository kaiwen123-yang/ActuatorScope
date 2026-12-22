"""Causal interventions relative to the first eligible robust action, with timing held fixed."""
from common import *
import b2_value_score as vs,b2_valuebase as base,b2_plant as b,b2_data as data
import abc_score as bs
import sys
DIR=b.HOME/"safe"
DIR.mkdir(exist_ok=True)
def view(array,reference):
    tick=np.maximum(reference,0)//5
    return array[np.arange(len(reference)),tick]
def dominate(cost,reference,pick):
    # Prediction changes are allowed only at a physical opportunity. Otherwise decline to intervene.
    r=view(cost,reference)
    baseline=r[np.arange(len(r)),pick]
    delta=r-baseline[:,None]
    valid=((delta[:,:,1:]<=1e-8).all(-1)&(delta[:,:,0]<-1e-6))
    choice=np.where(valid.any(-1),np.where(valid,delta[:,:,0],np.inf).argmin(1),pick)
    return np.where(reference>=0,reference//5*5+choice,-1)

def alternatives(q,ref,scores,physics):
    eligible=ref>=0
    pick=np.maximum(ref,0)%5
    forecast=scores[...,:9]*base.UNIT
    u=view(scores,ref)[np.arange(len(ref)),pick,9:13]
    # Class 1: worse/equal tracking and at least one higher burden.
    # Class 2: lower tracking error and no higher burden.
    out={}
    for name,cost in [('point',physics["point"]),('mean',physics["uniform"]),('learn',forecast),
        ('calibrated',physics['robust']+forecast-physics["uniform"])]:
        out[name]=dominate(cost,ref,pick)
    for th in (.1,.2,.25,.3,.4,.5):
        out[f"veto_{th}"]=np.where(eligible&(u[:,2]<th),-1,ref)
        out[f"reject_{th}"]=np.where(eligible&(u[:,1]>th),-1,ref)
        out[f"harm_{th}"]=np.where(eligible&(u[:,1]>th)&(u[:,1]>u[:,2]),-1,ref)
        out[f"rearm_{th}"]=base.policy(q,scores[...,11]>=th)
    return out
def summary(delta,choice,reference):
    y=base.realized(delta,choice);r=base.realized(delta,reference);d=y-r
    return dict(changed=int((choice!=reference).sum()),early=int(((choice>=0)&(choice//5!=reference//5)).sum()),
              better=int((d[:,0]<-1e-7).sum()),worse=int((d[:,0]>1e-7).sum()),
              higher=int((d[:,1:]>1.e-10).any(1).sum()),higher_base=int((y[:,1:]>1.e-10).any(1).sum()),
              avg=d.mean(0).tolist(),groups=d.reshape(-1,6,9).mean(0).tolist())
def run(tag,mode):
    check(tag in ('dev','cal'),"development")
    signal=vs.law(tag,mode)
    param=signal.mean(0)
    models,z,delta,origin=vs.scales(tag)
    q=models['robust'];ref=base.policy(q)
    selected=alternatives(q,ref,param,models)
    labels=base.realized(delta,ref)
    selected['ref']=ref
    selected['oracle']=dominate(delta,ref,np.maximum(ref,0)%5)
    save(DIR/f"{tag}_{mode}.npz",**selected)
    report(f"b2_gate_{tag}_{mode}",root=b.SPLITS[tag][0],parents=len(ref)//6,mode=mode,signature=vs.pred.src(),
      methods={k:summary(delta,v,ref) for k,v in selected.items()},source=sha(Path(__file__)))
    for k in ("learn","point","calibrated","mean","harm_0.2","rearm_0.25","oracle"):
        s=summary(delta,selected[k],ref)
        print(tag,mode,k,s['changed'],s['higher'],np.round(s['avg'],6))
if __name__=="__main__":
    verify()
    for tag in ("dev","cal"):run(tag,sys.argv[1])
