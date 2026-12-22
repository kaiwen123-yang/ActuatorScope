"""Joint paired controller audit. Compare observed branches to the same passive antecedent."""
from common import *
import b2_online as o,b2_plant as b,b2_pointscore as ps,b2_points as pnt,b2_refresh as ref,b2_model as net
import abc_score as summary
import sys

CONTROLS=("is_open","is_late","is_active","mh_open","mh_late","mh_active","mh_late_move","mh_active_move")
FIELDS=[0,1,2,3,4,6,7,8,9,5]
def warm(gn,tag):
    n=len(gn)
    f=gn//5
    pred=[]
    for i in range(0,b.SPLITS[tag][1],32):
        with np.load(ref.path(tag,i)) as z:pred.append(z["pred"])
    q=np.concatenate(pred)[np.arange(n),f]
    allowed=(q[:,1:,ps.BURDEN]<=q[:,:1,ps.BURDEN]+1e-10).all(2)
    new=np.where(allowed,q[:,1:,0],np.inf).argmin(1)
    return np.where(allowed.any(1),f*5+new,gn)
def collect(tag,modes,count):
    raw=__import__("b2_develop").refdata(tag)
    a=raw['predicted'][:,-1]
    controls={"hold":np.zeros_like(a)[None],"multiGN":a[None],"refit":warm(a,tag)[None]}
    diagnostics={}
    for label in modes:
        times=[]
        for seed in o.data.SEEDS:
            with np.load(o.name(tag,label,seed,count)) as h:
                expected=[*o.signature(),str(seed),str(count),*[sha(ref.path(tag,i)) for i in range(0,b.SPLITS[tag][1],32)]]
                if label!="physical":expected.append(sha(net.target(label,seed)))
                np.testing.assert_array_equal(h["sig"],expected)
                times.append({k:h[k] for k in h if k!="sig"})
        for key in CONTROLS:
            controls[label+"_"+key]=np.stack([v[key] for v in times])
        diagnostics[label]={k:np.mean([v[k]for v in times],(0,1)).tolist() for k in times[0]if k not in CONTROLS}
        for name in ("is","mh"):
            ident=lambda key:controls[label+"_"+name+"_"+key]
            np.testing.assert_array_equal(ident("open")//5,ident("late")//5)
            if name=="mh":
                for q in ("late","active"):
                    np.testing.assert_array_equal(ident(q)//5,ident(q+"_move")//5)
    truth=raw['truth']
    x={k:truth[np.arange(len(a))[None],v][:,:,FIELDS] for k,v in controls.items()}
    return x,controls,diagnostics

def paired(a,b,draws):
    # Positive differences favor the second controller in all reported metrics.
    diff=(a-b).mean(0)
    n=len(diff)//6
    case=diff.reshape(n,6,-1)
    y=case.mean(1)
    lo,hi=np.quantile(draws@y,[.025,.975],axis=0)
    pts=(a-b)[:,:,1:9]
    return dict(avg=y.mean(0).tolist(),lo=lo.tolist(),hi=hi.tolist(),
                better=int((y[:,0]>1e-7).sum()),worse=int((y[:,0]<-1e-7).sum()),
                any_up=float((pts< -1e-10).any(2).mean()),
                worst=float(y[:,0].min()),by_case=case.mean(0)[:,0].tolist())
def evaluate(tag,modes,count):
    x,a,diag=collect(tag,modes,count)
    n=b.SPLITS[tag][1];w=summary.draws(n)
    table={}
    for k,v in x.items():
        mean=v.mean(0).reshape(n,6,-1)
        increases=((v-x["hold"])[:,:,1:9]>1.e-10).any(2)
        table[k]=dict(avg=mean.mean((0,1)).tolist(),conditions=mean.mean(0).tolist(),
                tail5=float(np.sort(mean[:,:,0].mean(1))[-int(np.ceil(.05*n)):].mean()),
                any_up=float(increases.mean()),any_up_by_case=increases.reshape(len(v),n,6).mean((0,1)).tolist(),
                changed=float((a[k]!=0).mean()),seed_rms=v[:,:,0].mean(1).tolist())
    combos=[("multiGN","refit")]
    for m in modes:
        key=lambda s:m+"_"+s
        for first,last in (("is_open","is_late"),("is_late","is_active"),("is_open","mh_open"),
                           ("mh_open","mh_late"),("mh_late","mh_active"),("mh_late","mh_late_move"),
                           ("mh_late_move","mh_active_move")):
            combos.append((key(first),key(last)))
        for s in ("is_late","mh_active_move","mh_late_move"):
            combos.append(("refit",key(s)))
        if m!="joint" and "joint" in modes:
            combos.extend((key(c),"joint_"+c) for c in CONTROLS)
    contrasts={}
    for first,last in combos:
        d=paired(x[first],x[last],w)
        d.update(changed_first=float((a[first]//5!=a[last]//5).mean()),changed_plan=float((a[first]!=a[last]).mean()))
        contrasts[first+"__"+last]=d
    report("b2_online_"+tag,parents=n,worlds=count,columns=[b.FIELDS[k] for k in FIELDS],
           source=o.signature(),score=sha(Path(__file__)),table=table,contrasts=contrasts,diagnostics=diag)
    print(tag,[(k,round(y['avg'][0],5),round(y['any_up'],4)) for k,y in table.items()])
if __name__=="__main__":
    verify();evaluate(sys.argv[1],sys.argv[3:],int(sys.argv[2]))
