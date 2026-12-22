"""Fit after a paid identification maneuver. The 120ms choice uses no hidden labels.
Rebuild every altered observation and the actual state, including the streaming case."""
from common import *
import b3_active as active,b2_plant as b,b2_fork as f,b2_points as point,b2_inverse as inv
import sys
from concurrent.futures import ProcessPoolExecutor
DIR=b.HOME/"prepared"
DIR.mkdir(exist_ok=True)
def path(tag,i):return DIR/f"{tag}_{i:05d}.npz"
def src():return [*active.src(),*f.src(),sha(Path(__file__))]
def sig(tag,i):return np.array([*src(),*f.stamp(tag,i),sha(active.path(tag,i))])
def actions(tag,i,flag):
    with np.load(active.path(tag,i)) as p:
        np.testing.assert_array_equal(p["sig"],active.sig(tag,i))
        ids=(2*(np.arange(len(flag))//6)+flag.astype(int))
        return p["command"][ids],p["picked"][ids]
def initialize(d,c,y,sd):
    # Exactly the same five-start robust criterion as the passive initial fit.
    x=inv.fit(d,c,y,sd,iters=8)
    z,loss,start=point.solve(d,c,y,sd,x["z8"].astype("f").astype(float),x["val8"].astype("f").astype(float))
    return z.astype("f")
def task(job):
    tag,i=job
    target=path(tag,i)
    if target.exists():
        with np.load(target) as q:np.testing.assert_array_equal(q['sig'],sig(tag,i))
        return
    d,true,ref,sd,eps,steps,origin=f.inputs(tag,i)
    commands,choice=actions(tag,i,d[:,12])
    n,options=choice.shape
    labels,first,reverse=np.unique(choice.ravel()+np.arange(n).repeat(options)*100,return_index=True,return_inverse=True)
    at,method=first//options,first%options
    check(choices_valid(choice,origin,commands),"eligibility")
    cmd=ref[at].copy()
    cmd[:,12:24]=commands[at,method]
    obs,state,_,_=b.run(d[at],true[at],cmd,sub=4)
    sensor=b.quant(obs,eps[at,:36],sd[at,None])
    reports=sensor[reverse].reshape(n,options,36,2)
    np.testing.assert_array_equal(reports[:,:,:12],np.broadcast_to(reports[:,:1,:12],(n,options,12,2)))
    stats=state[reverse].reshape(n,options,12)
    latched=(d[:,12]<.5)
    np.testing.assert_array_equal(reports[latched,:,24:],np.broadcast_to(reports[latched,:1,24:],(latched.sum(),options,12,2)))
    np.testing.assert_allclose(stats[latched,:,:7],np.broadcast_to(stats[latched,:1,:7],(latched.sum(),options,7)),atol=1.e-11)
    loc=origin[at].copy()
    ids=np.flatnonzero(labels%100)
    if not i:
        j=np.flatnonzero(labels%100==0)
        refit=initialize(d[at[j]],cmd[j],sensor[j],sd[at[j]])
        np.testing.assert_array_equal(refit,origin[at[j]])
    for k in range(0,len(ids),96):
        ix=ids[k:k+96]
        loc[ix]=initialize(d[at[ix]],cmd[ix],sensor[ix],sd[at[ix]])
    priors=loc[reverse].reshape(n,options,16)
    np.testing.assert_array_equal(priors[:,0],origin)
    save(target,sig=sig(tag,i),initial=priors,command=commands,state=stats,picked=choice,unique=len(ids))
def choices_valid(choice,origin,commands):
    return (choice.min()>=0 and choice.max()<100 and (choice[:,0]==0).all() and (commands[:,0]==0).all()
            and len(choice)==len(origin) and (commands[:,:,10:]==0).all())
def inputs(tag,i,mode):
    d,z,c,sd,eps,step,x=f.inputs(tag,i)
    j=active.NAMES.index(mode)
    with np.load(path(tag,i)) as v:
        np.testing.assert_array_equal(v["sig"],sig(tag,i))
        loc=v["initial"][:,j];cmd=c.copy();cmd[:,12:24]=v["command"][:,j]
    if j==0:
        np.testing.assert_array_equal(x,loc);np.testing.assert_array_equal(cmd,c)
    return (d,z,cmd,sd,eps,step,loc)
if __name__=="__main__":
    verify();b.function()
    tags=sys.argv[1:]
    check(all(t in ("dev","cal","pilot")for t in tags),"development")
    tasks=[(t,i)for t in tags for i in range(0,b.SPLITS[t][1],32)]
    start=time.monotonic()
    with ProcessPoolExecutor(int(os.getenv("AS_WORKERS",14)))as pool:
        for j,val in enumerate(pool.map(task,tasks)):
            if j%8==0:print("fit",j,len(tasks),round(time.monotonic()-start,1),flush=True)
    for tag in tags:
        counts=[]
        for i in range(0,b.SPLITS[tag][1],32):
            with np.load(path(tag,i)) as q:counts.append(int(q["unique"]))
        print(tag,sum(counts),flush=True)
