"""Timing diagnostics, fixed physical eligibility. Never optimize thresholds on a confirmation fold."""
from common import *
import b2_clock as c,b2_anticipate as future,b2_wait_data as wait,b2_valuebase as v,b2_plant as b
import sys
def choose(offer,defer,once=False):
    ok=offer>=0
    if once:
        defer=defer&(np.cumsum(ok,axis=1)==1)
    return wait.choice(offer,np.where(ok&~defer,offer,-1))
def forecasts(tag,mode,offer):
    a=[]
    for s in c.data.SEEDS:
        with np.load(c.result_path(tag,mode,s)) as z:
            np.testing.assert_array_equal(z["sig"],c.eval_ids(tag,mode,s))
            np.testing.assert_array_equal(z["offer"],offer)
            a.append(z["output"])
    return np.stack(a)
def physical(offer,extra):
    casename=("worst","mean","low")
    out=dict(ref=choose(offer,np.zeros(offer.shape,bool)))
    now=extra[...,81:90]
    for x in (.25,.5,1.,2.):
        out[f"floor{x}"]=choose(offer,(np.arange(12)[None]<2)&(now[...,0]*4>-x))
    for k,start in zip(casename,(0,11,22)):
        price=extra[...,start:start+9]
        for ratio in (.5,1.,2.):
            out[k+str(ratio)]=choose(offer,price[...,0]<ratio*now[...,0])
        out[k+"_safe"]=choose(offer,(price[...,0]<now[...,0])&(price[...,1:]<=now[...,1:]).all(-1))
    return out
def learned(offer,q,extensive=False):
    # All flags at time t depend on t or earlier. The policy has not yet executed a change.
    mean=q[...,9:18]
    out=dict(pareto=choose(offer,(mean[...,0]<0.)&(mean[...,1:]<=0.).all(-1)),
             net=choose(offer,q[...,20]>.5),net_once=choose(offer,q[...,20]>.5,True),
             improves=choose(offer,mean[...,0]<0.))
    if extensive:
        for threshold in (.025,.05,.10,.15,.20,.25,.30,.4,.5,.6,.75):
            for col,tag in [(20,"wait"),(19,"pwin")]:
                out[f"{tag}_{threshold}"]=choose(offer,q[...,col]>threshold)
        for penalty in (.1,.25,.5,1.,2.,4.):
            out["cost_"+str(penalty)]=choose(offer,mean[...,0]+penalty*mean[...,1:].clip(min=0.).max(-1)<0.)
    return out
def measured(action,offer,now):
    tick=np.where(action<0,0,action//5)
    row=np.arange(len(tick))
    check(((offer[row,tick]==action)|(action<0)).all(),"eligibility")
    return now[row,tick]*(action>=0)[:,None]
def row(offer,now,ref,action):
    y=measured(action,offer,now);base=measured(ref,offer,now)
    d=y-base;up=(d[:,1:]>1.e-10).any(1)
    return dict(changed=int((action!=ref).sum()),higher=int(up.sum()),direct_up=int((y[:,1:]>1.e-10).any(1).sum()),
                better=int((d[:,0]<-1.e-7).sum()),worse=int((d[:,0]>1.e-7).sum()),
                win=int(((d[:,0]<-1.e-7)&~up).sum()),avg=d.mean(0).tolist(),
                track_by_case=d.reshape(-1,6,9).mean(0)[:,0].tolist(),
                all_cases=bool((d.reshape(-1,6,9).mean(0)<=0).all()),
                burden=bool((d[:,1:].mean(0)<=0).all()),max_increase=d.max(0).tolist())
def run(tag):
    check(tag in ("dev","cal"),"development")
    offer,extra=c.collect(tag)
    actions=physical(offer,extra)
    for mode in c.MODES:
        pred=forecasts(tag,mode,offer)
        for label,choice in learned(offer,pred.mean(0),True).items():actions[f"{mode}_{label}"]=choice
        for s,p in zip(c.data.SEEDS,pred):
            for label,choice in learned(offer,p).items():actions[f"{mode}_{label}_{s}"]=choice
    # Only after freezing choices read the autonomous trajectory outcomes.
    a,later,now,continuation=wait.get(tag)
    np.testing.assert_array_equal(a,offer)
    reference=actions["ref"]
    np.testing.assert_array_equal(reference,wait.choice(offer,offer))
    table={k:row(offer,now,reference,z)for k,z in actions.items()}
    save(c.DIR/f"{tag}_actions.npz",**actions)
    report("b2_wait_"+tag,parents=len(a)//6,root=b.SPLITS[tag][0],
           strong=measured(reference,a,now).mean(0).tolist(),methods=table,
           code=[*c.src(),sha(Path(__file__))])
    def overview(k):
        a=table[k]
        return f"{k:27s} {a['changed']:4d} {a['higher']:4d} {a['avg'][0]:+.6f} {int(a['burden'])} {int(a['all_cases'])}"
    for k in ("floor1.0","worst1.0","worst_safe","joint_improves","joint_pareto","joint_net",
              "joint_net_once","matched_net","plain_net","no_preview_net","no_policy_net"):
        print(tag,overview(k))
    for prefix in ("joint","matched","plain","no_preview","no_policy"):
        names=[k for k in table if k.startswith(prefix+"_") and not k[-4:].startswith("410") and table[k]["burden"]]
        print("subset",prefix,sorted([overview(k)for k in sorted(names,key=lambda x:table[x]["avg"][0])[:2]]))
if __name__=="__main__":
    verify()
    for tag in sys.argv[1:]:run(tag)
