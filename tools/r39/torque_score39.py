"""Compare control preferences using exactly the same measured candidate outcomes."""
from base39 import *
from scipy.stats import t as student
from collections import defaultdict
import scale_execute39 as actual
import torque_goal39 as task
from torque_goal39 import d,plan,PILOT,TEST,G,EPS,TARGET,SQ,ST,RULES,METHODS

R=G/"report"
CORE=("qualified","gain","torque_Nm","position_mrad","bad","harm")
STATS=(*CORE,"switched","commands_differ","changed","relative_failure","reference_loss",
       "loss","dev_torque_Nm","dev_position_mrad","best_qualified","peak_Nm","current_A")
CASES=[("osc400",k)for k in RULES if k!="osc400"]+[("expected","middle")]
assert len(CASES)*len(CORE)==48


def source():
    return {**actual.source(),**task.source(),**signed(__file__)}


def files(tag):
    return [G/"actual"/(tag+"_target"+s)for s in (".csv",".npz",".json")]


def human_cost(v,solution):
    # Position and torque terms recomputed from the plant; no call to task.quadratic.
    q=solution["time"][...,0]
    tau=solution["time"][...,1]
    delta=q-v["ref"].astype("d")[:,None,None]
    pos=np.sqrt(np.sum(delta**2,-1)/20.)*1000.
    te=np.sqrt(np.sum((tau[:,:,None]-TARGET[None,None,:,None,:])**2,-1)/20.)
    price=(pos[:,:,None]/(1000.*SQ))**2+(te/ST)**2
    increase=solution["price"][...,1:]-solution["price"][:,:,:1,1:]
    unsafe=(increase>EPS).any(-1)
    gain=price[:,:,:,:1]-price
    qualified=np.where(unsafe[:,:,None],0.,gain)
    np.testing.assert_allclose(pos,solution["price"][...,0],atol=1.e-10,rtol=0.)
    return pos,te,price,unsafe,gain,qualified


def best_info(q):
    # Same sign can use a different plan, but the hidden scale cannot change the initial command.
    know=q[:,:2].max(3).mean(1)
    shared=q[:,:2].mean(1).max(2)
    opportunity=know-shared
    assert opportunity.min()>=-1.e-11
    return np.stack([know,shared,opportunity],2)


def execute(tag):
    v,h=d.get(tag),d.get(tag,True)
    chosen=task.current(tag)
    if tag!=PILOT:
        link=read(OUT/"state"/("scalecheck_"+tag+".json"))
        assert link["parents"]=={"targetlock":sha(OUT/"state/scalecheck_targetlock.json")}
        gate=read(OUT/"state/scalecheck_targetlock.json")
        assert gate["files"][str(task.LOCK.relative_to(OUT))]==sha(task.LOCK)and gate["end"]<=link["start"]
    trace=actual.get(tag)
    sent=[]
    for j in range(3):
        sequence,cost,_=actual.rollout(tag,v,h,j)
        np.testing.assert_array_equal(cost,trace["price"][:,j])
        np.testing.assert_array_equal(sequence[...,4:7],trace["time"][:,j])
        sent.append(sequence[...,0])
    sent=np.stack(sent,1)
    np.testing.assert_array_equal(sent[:,0],sent[:,1])
    pos,te,price,unsafe,gain,q=human_cost(v,trace)
    n=len(pos)
    a,b,c=np.arange(n)[:,None,None],np.arange(3)[None,:,None],np.arange(2)[None,None]
    opportunity=best_info(q)
    block=[]
    raw={}
    for m in METHODS:
        raw_choice=chosen[m]
        y=plan.fetch(tag,m)
        np.testing.assert_array_equal(task.lock_in(y,v["ref"]),raw_choice)
        for j,name in enumerate(RULES):
            k=raw_choice[:,:,:,j]
            both=a,b,c,k
            branch=a,b,k
            cmd=sent[branch]
            g=gain[both]
            q0=q[both]
            assert g.shape==(n,3,2)
            differs=(abs(cmd[:,:,0]-cmd[:,:,1])>EPS).any(-1)
            idx=k[:,:,0]!=k[:,:,1]
            assert not np.any(differs&~idx)
            if name=="position":
                assert not idx.any()
            actual_change=(abs(cmd-sent[:,:,None,0])>EPS).any(-1)
            np.testing.assert_array_equal(actual_change,trace["action"][branch])
            for scope,take in (("endpoints",slice(2)),("interior",slice(2,3))):
                avg=lambda x:x[:,take].astype("d").mean(tuple(range(1,x.ndim)))
                event=lambda x:x[:,take].reshape(n,-1).any(-1).astype("d")
                statistics=dict(qualified=avg(q0),gain=avg(g),torque_Nm=avg(te[both]),position_mrad=avg(pos[branch]),
                    bad=event(unsafe[branch]),harm=event(g< -1.e-10),switched=avg(idx),commands_differ=avg(differs),
                    changed=avg(actual_change),relative_failure=avg(unsafe[branch]),reference_loss=avg(price[...,0]),
                    loss=avg(price[both]),dev_torque_Nm=avg(te[...,0]),dev_position_mrad=avg(pos[:,:,0]),
                    best_qualified=avg(q.max(-1)),peak_Nm=avg(trace["price"][...,11][branch]),
                    current_A=avg(trace["price"][...,9][branch]))
                assert tuple(statistics)==STATS and all(x.shape==(n,) for x in statistics.values())
                np.testing.assert_allclose(statistics["reference_loss"]-statistics["loss"],statistics["gain"],rtol=0.,atol=1.e-11)
                if scope=="endpoints" and m=="joint":
                    raw[name]=np.column_stack([statistics[s]for s in CORE])
                block.append(dict(group=tag,driver=d.KINDS[tag],family=d.SPEC[tag][3],parents=n,
                      method=m,rule=name,scope=scope,**{key:float(z.mean())for key,z in statistics.items()}))
    f,p,r=files(tag)
    export(f,block)
    save(p,**raw,opportunity=opportunity)
    write(r,dict(tag=tag,table=sha(f),raw=sha(p),inputs=sha(actual.files(tag)[1]),
          choice=sha(task.paths(tag)[1]),source=source(),rows=len(block)))
    print(tag,n,len(block),opportunity.mean((0,1)).tolist(),flush=True)


def finish(pilot):
    tags=(PILOT,)if pilot else TEST
    panel=[]
    entries=[]
    bound=[]
    for tag in tags:
        f,p,r=files(tag)
        assert read(r)==dict(tag=tag,table=sha(f),raw=sha(p),inputs=sha(actual.files(tag)[1]),
               choice=sha(task.paths(tag)[1]),source=source(),rows=96)
        panel.extend(table(f))
        x=load(p)
        entries.append(x)
        for j in range(2):
            a=x["opportunity"][:,j]
            bound.append(dict(group=tag,driver=d.KINDS[tag],family=d.SPEC[tag][3],parents=len(a),sign=(1,-1)[j],
                 known=a[:,0].mean(),shared=a[:,1].mean(),gap=a[:,2].mean(),
                 disjoint=int((a[:,2]>1.e-10).sum()),maximum=a[:,2].max()))
    pairs=[]
    for before,after in CASES:
        a=np.stack([entry[before]-entry[after]for entry in entries])
        k,n,p=a.shape
        assert (k,n,p)==((1,64,6)if pilot else (8,512,6))
        mean=a.mean((0,1))
        err=np.sqrt(a.var(1,ddof=1).sum(0)/n)/k
        margin=student.isf(.025/48.,n-1)*err
        for j,v in enumerate(CORE):
            pairs.append(dict(first=before,second=after,metric=v,parents=k*n,family=48,
                  point=mean[j],lower=mean[j]-margin[j],upper=mean[j]+margin[j],
                  positive=int((a[:,:,j]>1.e-10).sum()),negative=int((a[:,:,j]<-1.e-10).sum())))
    groups=defaultdict(list)
    for line in panel:
        groups[line["method"],line["rule"],line["scope"]].append(line)
    means=[]
    for (m,name,scope),rows in groups.items():
        assert len(rows)==len(tags)
        means.append(dict(method=m,rule=name,scope=scope,groups=len(tags),parents=sum(int(x["parents"])for x in rows),
               **{k:np.mean([float(x[k])for x in rows])for k in STATS}))
    base="pilot_target"if pilot else "target"
    for key,rows in (("means",means),("pairs",pairs),("cells",panel),("value",bound)):
        export(R/f"{base}_{key}.csv",rows)
    write(R/f"{base}_check.json",dict(source=source(),stats=len(panel),pairs=len(pairs),scenarios=len(bound),
             order=None if pilot else sha(task.LOCK),decisions={k:sha(files(k)[-1])for k in tags}))
    print("rows",len(panel),len(bound),flush=True)


if __name__=="__main__":
    if sys.argv[1]=="pilot":
        execute(PILOT)
        finish(True)
    elif sys.argv[1]=="all":
        finish(False)
    else:
        execute(sys.argv[1])
