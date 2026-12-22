"""Stable actuator control update. Common incumbent, then a request for another Pareto improvement."""
from common import *
import b2_stable as stable,b2_decisions as dc,b2_plant as b,b2_data as data,b2_read as net
import sys
DIR=b.HOME/"guarded"
DIR.mkdir(exist_ok=True)
ALPHAS=(.125,.25,.5,1.)
def solve(p,q,initial):
    proposal=stable.improve(p,initial)
    revised=stable.revise(q,proposal,"dominance")
    assert np.array_equal(proposal//5,revised//5)
    return proposal,revised
def baseline(dataset):
    truth,point,p,q,span,refit,_=dataset
    idx=np.zeros(len(p),int)
    inc=stable.improve(point,idx)
    direct=stable.improve(p,idx)
    alt,change=solve(p,q,inc)
    return dict(raw=idx,point=inc,refit=stable.revise(refit,inc,"dominance"),integrate=direct,
                integrate_late=stable.revise(q,direct,"dominance"),first=alt,physics=change)
def net_policy(dataset,delta,actions,alpha=1.):
    truth,point,p,q,span,refit,_=dataset
    # Forecast only: the estimate of a zero differential common to all support points is kept zero.
    a=p+alpha*np.where(span<=1.e-7,0.,delta[0])
    b1=q+alpha*np.where(span<=1.e-7,0.,delta[1])
    a[:,0]=0.
    initial,final=solve(a,b1,actions["point"])
    return dict(initial=initial,full=final,common=stable.revise(b1,actions["first"],"dominance"),
            again=solve(a,b1,actions["first"])[1])
def compare(y,a,r):
    # n conditions x 9 metrics. Compare seed or ensemble decisions on the same realized physical trajectories.
    outcome=stable.branch(y,a)
    current=stable.branch(y,r)
    d=outcome-current;v=d.reshape(-1,6,9).mean(0)
    raw=outcome-y[:,0]
    return dict(mean=outcome.mean(0).tolist(),delta=d.mean(0).tolist(),delta_q=v[:,0].tolist(),
        higher_mean=(v[:,1:]>0).sum(1).tolist(),higher_reference=int((d[:,1:]>1.e-10).any(1).sum()),
        higher_raw=int((raw[:,1:]>1.e-10).any(1).sum()),gain=int((d[:,0]<-1.e-7).sum()),
        loss=int((d[:,0]>1.e-7).sum()),changed=int((a!=r).sum()),changed_first=int((a//5!=r//5).sum()),
        worst=float(d[:,0].max()),best=float(d[:,0].min()))
def run(tag,modes):
    verify();check(tag in ("dev","pilot","cal"),"development")
    d=stable.inputs(tag);x=d[0];bench=baseline(d)
    result={"controls":{k:compare(x,a,bench['point']) for k,a in bench.items()}}
    plan={**bench}
    for mode in modes:
        q=dc.predictions(tag,mode)
        group={}
        for alpha in ALPHAS:
            label=str(alpha)
            ens=net_policy(d,[v.mean(0) for v in q[:2]],bench,alpha)
            for k,v in ens.items():
                name=label+"_"+k
                group[name]=compare(x,v,bench['first' if k=='initial' else 'physics'])
                plan[mode+"_"+name]=v
        for j,s in enumerate(data.SEEDS):
            val=net_policy(d,[v[j] for v in q[:2]],bench)
            name="seed_"+str(s)
            group[name]=compare(x,val["full"],bench["physics"])
            plan[mode+"_"+name]=val["full"]
        result[mode]=group
        print(mode,[(k,round(z["mean"][0],6),z["higher_raw"],sum(z["higher_mean"]))for k,z in group.items()if k.endswith("_full")],flush=True)
    save(DIR/(tag+".npz"),**plan)
    report("b2_accept_"+tag,source=sha(Path(__file__)),stable=sha(Path(stable.__file__)),
           results=result,n=len(x)//6,fields=stable.c.lim.CHANNELS[:9])
if __name__=="__main__":run(sys.argv[1],sys.argv[2:] or net.MODES)
