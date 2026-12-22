"""Post-hoc diagnosis of changed plans. Relative burden gate and shared-prefix opportunity."""
from common import *
import b2_decisions as dc,b2_plant as b,b2_data as data
import sys
def incumbent(q,k):
    return q[np.arange(len(k)),k]
def choose(q,current,trade=0.):
    # Only accept an estimated improvement over the *planned* command, not a fresh comparison to the raw reference.
    d=q-incumbent(q,current)[:,None]
    feasible=(d[:,:,1:]<=1.e-7).all(2)&(d[:,:,0]<-trade-1.e-7)
    best=np.where(feasible,d[:,:,0],np.inf).argmin(1)
    return np.where(feasible.any(1),best,current)
def replace(x,a,static=False):
    p,q=x
    pick=choose(p,a) if static else a.copy()
    prefix=pick//5
    second=q.reshape(-1,5,5,9)[np.arange(len(q)),prefix]
    return pick,5*prefix+choose(second,pick%5)
def audit(truth,a,b):
    y=incumbent(truth,b);ref=incumbent(truth,a)
    d=y-ref
    changed=(a!=b);better=d[:,0]<-1.e-7
    up=(d[:,1:]>1.e-10).any(1)
    return dict(changed=int(changed.sum()),better=int(better.sum()),worse=int((d[:,0]>1.e-7).sum()),
                any_up=int(up.sum()),win_no_up=int((better&~up).sum()),mean=d.mean(0).tolist(),
                tail=float(d[:,0].max()),best=float(d[:,0].min()),worst_id=int(d[:,0].argmax()))
def diagnose(tag,modes):
    dataset=dc.arrays(tag)
    truth,point,prior,posterior,span=dataset
    baseline=dc.policy(point,None)[0]
    a0,b0=dc.policy(prior,posterior)
    tables={}
    for mode in ["physics",*modes]:
        if mode=="physics":p,q=prior,posterior
        else:
            result=dc.predictions(tag,mode)
            p,q=dc.correct(dataset,[a.mean(0) for a in result],1.)
        a,l=dc.policy(p,q)
        _,r=replace((p,q),a)
        _,common=replace((p,q),a0)
        _,ub=replace((p,truth),a)
        _,ct=replace((p,truth),a0)
        sw,st=replace((p,q),baseline,True)
        stricter=choose(p,a0)
        out=dict(open_vs_point=audit(truth,baseline,a),blind_replan=audit(truth,a,l),
                 late_dominance=audit(truth,a,r),same_start=audit(truth,a0,common),
                 replace_physics=audit(truth,a0,stricter),oracle=audit(truth,a,ub),
                 common_oracle=audit(truth,a0,ct),point_cascade=audit(truth,baseline,sw),
                 combined=audit(truth,baseline,st))
        tab=out["blind_replan"]
        # Is a missed commitment classified as unsafe more often than an improved alternative?
        bad=(incumbent(q,a)[:,1:]>1.e-7).any(1)
        out["miss"]=dict(count=int(bad.sum()),switch=int((bad&(a!=l)).sum()),
                         replan_on_bad=audit(truth,a,np.where(bad,l,a)),replan_else=audit(truth,a,np.where(bad,a,l)))
        tables[mode]=out
        print(mode,[(k,v["changed"],round(v['mean'][0],6),v["any_up"]) for k,v in out.items() if k!="miss"])
    report('b2_guard_'+tag,root=b.SPLITS[tag][0],count=len(truth),parents=len(truth)//6,
           results=tables,source=sha(Path(__file__)))
if __name__=="__main__":
    verify();check(sys.argv[1] in ("dev","cal"),"dev only");diagnose(sys.argv[1],sys.argv[2:])
