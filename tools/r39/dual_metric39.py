"""Score each parent once. Preserve the two physical branches and the masked controller."""
from base39 import *
import dual_data39 as data
import dual_policy39 as p
import dual_truth39 as plant
from dual_data39 import D,PILOT,TEST,K,TASKS
from dual_policy39 import NAMES,ROUTES
from alias_labels39 import sim
from scipy.stats import t as student

MEASURES=("gain_mrad","qualified_mrad","bad","harm")
POLICIES=[("pair",route)for route in ROUTES]+[(m,"active")for m in NAMES if m!="pair"]
LABELS=[route if m=="pair"else "with_"+m for m,route in POLICIES]
TESTS=("natural","direct_value","total","separation","reverse","bit",
       "with_sensor","with_direct","with_nodiff","with_equal","with_single","information_DID")
assert len(TESTS)==12 and len(set(LABELS))==len(POLICIES)==18
TOL=1.e-7
OUTDIR=D/"report"


def paired(a):
    return .5*(a[::2].astype("d")+a[1::2])


def event(a):
    return np.logical_or(a[::2],a[1::2]).astype("d")


def evaluate(cost):
    difference=cost-cost[:,0:1,0:1]
    gain=-difference[...,0]
    bad=(difference[...,1:]>sim.EPS).any(-1)
    qual=np.where(bad,0.,gain)
    assert (qual[:,0,0]==0.).all()
    return gain,qual,bad,difference[...,1:]


def read_stage(tag,m,k):
    if tag==PILOT:
        return load(p.files(tag,m,k)[0])
    return p.fetch(tag,m,k)


def actual_means(view,h,rx,trace):
    # Quantized binary likelihood, conditional on both exact mechanical explanations.
    n=len(h["extra"])
    hist=np.broadcast_to(h["past"][:,None,-4:,:3],(n*2,7,4,3))
    seen=np.broadcast_to(view["packet"][:,None,-4:],(n*2,7,4,3))
    mean=np.concatenate((hist,trace[...,1:4]),2).reshape(n,2,7,12,3)
    observed=np.concatenate((seen,rx),2).reshape(n,2,7,12,3)
    prob=data.lab.probe.conditional(observed,mean)
    fail=np.minimum(prob,1.-prob).mean(1)
    rows=[]
    pos=h["extra"]>0.
    assert np.all(fail[~pos]==.5)
    for j in range(7):
        for tick in range(4,13):
            y=observed[:,:,j,:tick]
            x=mean[:,:,j,:tick]
            same=(y[:,0]==y[:,1]).all((1,2))
            quiet=(x[:,0]==x[:,1]).all((1,2))
            assert (same|~quiet).all() and (fail[quiet,j,tick]==.5).all()
            rows.append(dict(prefix=j,after=tick-4,positive=int(pos.sum()),
                 equal_means=int((quiet&pos).sum()),equal_packets=int((same&pos).sum()),
                 error=fail[pos,j,tick].mean()))
    return rows


def arm_values(model,route,memory,w,v,true,trace,h,fields):
    r=np.arange(len(w["prior"]))
    choice=w["which"][:,ROUTES.index(route)]
    k=v["index"][r,choice,memory]
    loc=r,choice,k
    g,q,b,d=fields
    base=true["sent"][:,0,0]
    action=true["sent"][loc]
    diff=np.abs(action-base)>1.e-12
    changed=(choice!=0)|diff.any(-1)
    visible=v["mass"][r,choice,memory]
    ext=v["external"][r,choice,memory]
    target=trace[r,choice,-1,4:7]
    forecast=v["forecast"][r,choice,memory]
    start=h["extra"]
    role=(r%2==0).astype("d")
    margin=1.e-12
    other=v["index"][r,choice,1-memory]
    compare=true["sent"][r,choice,other]
    change=abs(compare-action)>margin
    assert not change[:,0].any()
    assert not change[k==other].any()
    qgain=paired(q[loc])
    dg=d[loc]
    unsafe=b[loc]
    assert ((g[loc]==0.)|changed).all()
    guess=w["utility"][r,choice,:,k]
    score=guess[:,0]*visible+guess[:,1]*(1.-visible)
    win=w["information"][r,choice]
    direct=w["common"][r,choice]
    selected_value=w["prior_value"][r,choice]
    revenue=np.where(unsafe,np.minimum(0.,g[loc])-.5-.5*dg.max(-1)/.01,g[loc])
    # Dynamics can make an indexed plan and a new command differ. Keep both.
    raw=dict(gain_mrad=paired(g[loc]),qualified_mrad=qgain,bad=event(unsafe),harm=event(g[loc]<-TOL),
       probe=event(choice!=0),command_change=event(changed),suffix_nonzero=event(k!=0),
       sensor_switch=event(k!=other),sensor_changes_command=event(change.any(1)),
       sensor_changes_first=event(change[:,1]),bad_arm=paired(unsafe),active_arm=paired(choice!=0),
       error10mrad=event(g[loc]<-10.),added_utility_mrad=paired(revenue),
       estimated_at_commit=paired(selected_value),individual_estimate=paired(score),
       info_mrad=paired(win),extra_info_mrad=paired(win-w["information"][:,0]),
       direct_gain_mrad=paired(direct-w["common"][:,0]),capacity_mrad=paired(w["full"][r,choice]-direct),
       any_switchpoint=event(w["switches"][r,choice]>0),
       separation=paired(w["separation"][r,choice]),
       brier=paired((visible-role)**2),external_mae_Nm=paired(abs(ext-role*np.repeat(start,2))),
       position_mae_mrad=1000.*paired(abs(target[:,0]-forecast[:,0])),
       shaft_mae_Nm=paired(abs(target[:,1]-forecast[:,1])),
       current_mae_A=paired(abs(target[:,2]-forecast[:,2])),
       marginal_failure=event(unsafe&(dg.max(1)<=1.e-4)))
    # Compute balanced, tie-aware correctness directly for both equal-prior classes.
    raw["true_class"]=paired(np.where(visible==.5,.5,(visible>.5)==role))
    raw["rho_mae_Nm"]=paired(abs(w["amplitude"]-np.repeat(start,2)))
    assert all(a.shape==start.shape and np.isfinite(a).all()for a in raw.values())
    if route=="natural":
        assert not choice.any()
    if model=="single":
        assert not raw["sensor_switch"].any()
    known=paired(q.max((1,2)))
    assert np.all(qgain<=known+1.e-10)
    return raw,dict(prefix=choice,index=k,gain=g[loc],sent=action,burden=dg,unsafe=unsafe,
                    qualified=q[loc],decision_score=score,command_changed=changed)


def comparisons(block):
    result={}
    for key in TESTS:
        if key=="information_DID":
            out=(block["active",1]-block["active",0])-(block["natural",1]-block["natural",0])
        else:
            out=block["active",1]-block[key,1]
        assert out.shape[1]==4 and np.isfinite(out).all()
        result[key]=out
    return result


def interval(arr,family,level=.05):
    # arr has shape (independent groups, parents, metrics). The groups receive equal weight.
    groups,n,width=arr.shape
    assert n>1 and width==len(MEASURES)
    mu=arr.mean((0,1))
    scale=np.sqrt(arr.var(1,ddof=1).sum(0)/n)/groups
    bound=student.isf(.5*level/family,n-1)*scale
    return mu,mu-bound,mu+bound


def benchmark(name,values,size):
    rows=[]
    for key in TESTS:
        a=np.stack([d[key]for d in values])
        mu,lo,hi=interval(a,size)
        for j,k in enumerate(MEASURES):
            rows.append(dict(population=name,versus=key,metric=k,parents=int(a.shape[0]*a.shape[1]),
                groups=len(values),family=size,difference=mu[j],lower=lo[j],upper=hi[j],
                positive=int((a[...,j]>1.e-12).sum()),negative=int((a[...,j]<-1.e-12).sum()),
                zero_variance=int(lo[j]==hi[j])))
    return rows


def oracle(tag,true,pos):
    _,q,_,_=evaluate(true["cost"])
    full=paired(q.max(-1))
    common=paired(q).max(-1)
    assert (full>=common-1.e-10).all()
    rows=[]
    for a in range(7):
        delta=full[pos,a]-common[pos,a]
        rows.append(dict(group=tag,task=TASKS[tag],driver=K[tag],parents=int(pos.sum()),prefix=a,
            qualified_if_known=full[pos,a].mean(),qualified_if_shared=common[pos,a].mean(),
            perfect_gap=delta.mean(),different_optima=int((delta>1.e-10).sum()),
            max_common_gain=common[pos].max(1).mean(),max_split_gain=full[pos].max(1).mean(),
            free_prefix_oracle=full[pos].max(1).mean()-full[pos,0].mean()))
    return rows
