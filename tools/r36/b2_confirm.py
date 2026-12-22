"""Confirm selected controllers on hidden simulator folds. Scores read truth only after action IDs are fixed."""
from common import *
import b2_plant as b,b2_data as data,b2_model as m,b2_read as net,b2_readout as dec,b2_points as pt
import b2_stable as stable,b2_accept as ac,b2_precision as fine
import abc_score as old, b2_decisions as decisions
import sys
DIR=b.HOME/"confirm"
DIR.mkdir(exist_ok=True)
PRIMARY="decision"
def report_card(y,ref):
    d=y-ref
    v=y.reshape(-1,6,9);dv=d.reshape(-1,6,9)
    q=dv.mean(1)
    return dict(avg=v.mean((0,1)).tolist(),delta=q.mean(0).tolist(),by_case=dv.mean(0).tolist(),
                count_higher=(d[:,1:]>1e-10).any(1).sum().item(),
                more_by_axis=(d[:,1:]>1e-10).sum(0).tolist(),
                worse_q=(d[:,0]>1e-7).sum().item(),better_q=(d[:,0]<-1e-7).sum().item(),
                worst_q=float(d[:,0].max()),worst_id=int(d[:,0].argmax()),worst5=float(np.sort(v[:,:,0].mean(1))[-int(np.ceil(len(v)*.05)):].mean()))
def contrast(x,y,draws):
    # All signs: comparator - candidate, positive favors candidate. Parents remain paired.
    delta=(x-y).reshape(-1,6,9)
    value=delta.mean(1)
    estimate=value.mean(0)
    boot=draws@value
    q=np.quantile(boot,[.025,.975],axis=0)
    group=delta.mean(0)
    risk=((y-x)[:,1:]>1.e-10).any(1)
    improved=(x[:,0]-y[:,0])>1.e-7
    tail=(x[:,0]-y[:,0]).reshape(-1,6).mean(1)
    return dict(gain=estimate.tolist(),lo=q[0].tolist(),hi=q[1].tolist(),
         by_case=group.tolist(),groups_meeting_direction=int(((group[:,0]>0)&(group[:,1:]>=0).all(1)).sum()),
         trade=int(risk.sum()),gain_no_trade=int((improved&~risk).sum()),changed=int((abs(y[:,0]-x[:,0])>1e-7).sum()),
         loss_gt1=int((tail< -1).sum()),win_gt1=int((tail>1).sum()))
def simultaneous(x,y,draws):
    n=len(x)//6
    delta=(x-y).reshape(n,6,9)
    cols=np.concatenate([delta.mean(1,keepdims=True),delta],1).reshape(n,-1)
    point=cols.mean(0);se=cols.std(0,ddof=1)/np.sqrt(n)
    dev=draws@cols-point[None]
    cutoff=float(np.quantile((dev/se.clip(1.e-14)).max(1),.975))
    lower=point-cutoff*se
    return dict(critical=cutoff,mean=point.reshape(7,9).tolist(),lower=lower.reshape(7,9).tolist(),
        nonzero=(se>1.e-14).reshape(7,9).tolist(),supported=bool(((se>1.e-14)&(lower>=0)).all() and (lower[::9]>0).all()))
def freeze_choices(tag,modes,savefile=None):
    signals=stable.inputs(tag)
    # Explicitly withhold teacher rows and save plan ids before the evaluation step.
    truth=signals[0];signals[0]=None
    controls=ac.baseline(signals)
    plans={k:v.copy() for k,v in controls.items()}
    for mode in modes:
        scores=ac.dc.predictions(tag,mode)
        for key in range(4):
            pair=[v.mean(0) for v in scores[:2]] if key==3 else [v[key] for v in scores[:2]]
            chosen=ac.net_policy(signals,pair,controls,1.)
            name=mode+("" if key==3 else "_"+str(key))
            plans[name]=chosen["full"]
            if key==3:
                plans[name+"_early"]=chosen["initial"]
                plans[name+"_same"]=chosen["common"]
            np.testing.assert_array_equal(chosen["initial"]//5,chosen["full"]//5)
            check(np.isin(chosen["full"],np.arange(25)).all(),"unavailable action")
    if savefile is not None:
        if savefile.exists():
            with np.load(savefile) as z:
                check(set(z.files)==set(plans),"prediction scope")
                for k in z:np.testing.assert_array_equal(z[k],plans[k])
        else:save(savefile,**plans)
    return plans,truth
def analyze(tag,modes):
    dest=DIR/f"{tag}_picks.npz"
    choices,truth=freeze_choices(tag,modes,dest if tag in ("test","repeat") else None)
    hi=fine.load(tag)[:,:,stable.c.lim.CHANNELS[:9]]
    n=len(truth)//6
    m0=stable.branch(truth,choices["point"])
    base=stable.branch(truth,choices["raw"])
    read=lambda v:{k:stable.branch(v,q)for k,q in choices.items()}
    y=read(truth);dense=read(hi)
    w=old.draws(n).astype(float)
    names=("raw","point","refit","integrate","integrate_late","first","physics",*modes)
    summaries={};checks={}
    for k in names:
        res=report_card(y[k],base)
        res["replay"]=dense[k].mean(0).tolist()
        res["refined_higher"]=int(((dense[k]-dense["raw"])[:,1:]>1.e-10).any(1).sum())
        res["worst_abs_replay"]=abs(dense[k]-y[k]).max(0).tolist()
        summaries[k]=res
    pairs=[("point","physics"),("point","refit"),("first","physics"),("refit","physics")]
    pairs.extend([("physics",m) for m in modes])
    pairs.extend([("physics",m+"_same") for m in modes])
    pairs.extend([("first",m+"_early") for m in modes])
    if PRIMARY in modes:
        pairs.extend([(m,PRIMARY) for m in (*modes,"point","refit","integrate") if m!=PRIMARY])
    for l,r in pairs:checks[l+"__"+r]=contrast(y[l],y[r],w)
    same={k:[(y["physics"]-y[k+"_"+str(j)]).mean(0).tolist()for j in range(3)] for k in modes}
    allbound={}
    if PRIMARY in modes:
        for k in ("physics","plain","point","refit"):
            if k not in y:continue
            allbound[k]=simultaneous(y[k],y[PRIMARY],w)
        allbound["physics_refine"]=simultaneous(dense["physics"],dense[PRIMARY],w)
    report("b2_audit_"+tag,parents=n,root=b.SPLITS[tag][0],fields=decisions.FIELDS,summary=summaries,
           comparisons=checks,by_seed=same,simultaneous=allbound,source=sha(Path(__file__)),
           plan_hash=sha(dest) if tag in ("test","repeat") else None)
    print(tag,[(k,round(v['avg'][0],6),v['count_higher']) for k,v in summaries.items()])
    if PRIMARY in modes:
        print("primary gain",checks['physics__decision']['gain'],"supported",allbound['physics']['supported'])
if __name__=="__main__":
    verify();analyze(sys.argv[1],sys.argv[2:] or net.MODES)
