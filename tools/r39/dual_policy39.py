"""A chooses a prefix, B predicts sensor histories and both mechanisms, C chooses a continuation."""
from base39 import *
from scipy.special import ndtr
import dual_value39 as rules
import dual_world39 as worlds
import dual_truth39 as truth
import dual_data39 as data
from dual_world39 import MODELS
from dual_data39 import D,TEST,CAL,PILOT,TASKS,UNIT,SIGMA
from dual_truth39 import FIRST,SECOND

NAMES=(*MODELS,"sensor")
ROUTES=("active","natural","direct_value","total","separation","reverse","bit",
        "p5","m5","p15","m15","p30","m30")
COV=D/"channel/frozen.json"
VAR=np.tile(SIGMA**2+UNIT**2/12.,8)
FLIP=np.array([0,2,1,4,3,6,5])
BINARY=1.e-7


def source():
    return {**worlds.source(),**signed(__file__,rules.__file__,truth.__file__)}


def covariance(residual):
    assert residual.ndim==3 and residual.shape[1:]==(7,24)
    n=len(residual)
    assert n>=2
    mean=residual.mean(0)
    err=residual-mean
    S=err.transpose(1,2,0)@err.transpose(1,0,2)/(n-1.)
    R=.9*S+.1*S*np.eye(24)[None]+np.diag(VAR)
    L=np.linalg.cholesky(R)
    inverse=np.linalg.solve(R,np.broadcast_to(np.eye(24),R.shape))
    np.testing.assert_allclose(R@inverse,np.broadcast_to(np.eye(24),R.shape),rtol=1.e-8,atol=1.e-9)
    return dict(center=mean,precision=inverse,spread=R,factor=L)


def sensor():
    return dict(center=np.zeros((7,24)),precision=np.broadcast_to(np.diag(1./VAR),(7,24,24)))


def residuals(x,received):
    # Calibration only. We may use the simulator's class order for these six groups.
    n=len(received)
    row=np.arange(n)
    q=x["mean"][row,:,row%2]
    assert q.shape==received.shape
    return (received-q).reshape(n,7,24)


def cfile(name,task):
    return D/"channel"/f"{name}_{task}.npz"


def train_channel():
    report=[]
    meta={}
    for task in data.TASK:
        group=[k for k in CAL if TASKS[k]==task]
        assert len(group)==2
        rx={k:truth.observed(k)for k in group}
        for method in MODELS:
            err=np.concatenate([residuals(worlds.fetch(k,method),rx[k])for k in group])
            assert err.shape==(2048,7,24)
            model=covariance(err)
            f=cfile(method,task)
            save(f,**model)
            meta[f.name]=sha(f)
            for i,m in enumerate(model["spread"]):
                diag=np.sqrt(np.diag(m)).reshape(8,3)
                report.append(dict(task=task,model=method,prefix=i,parents=1024,
                 mean_angle_rad=diag[:,0].mean(),mean_velocity=diag[:,1].mean(),mean_current_A=diag[:,2].mean(),
                 condition=np.linalg.cond(m),minimum_eigenvalue=np.linalg.eigvalsh(m).min()))
    export(D/"report/dual_channel.csv",report)
    write(COV,dict(models=meta,source=source(),split=sha(worlds.SPLIT),
        receipts={k:sha(truth.prefix(k)[-1])for k in CAL},counts=len(report)))
    print("channel",len(meta),len(report),flush=True)


def channel(method,task):
    index=read(COV)
    assert index["source"]==source()
    if method=="sensor":
        return sensor()
    f=cfile(method,task)
    assert index["models"][f.name]==sha(f)
    return load(f)


def payoff(x):
    cost=x["trajectory"].astype("d")
    assert cost.shape[1:]==(7,2,17,9)
    increase=cost-cost[:,:1,:,:1]
    gain=-increase[...,0]
    burden=increase[...,1:].max(-1)
    value=np.where(burden<=BINARY,gain,np.minimum(0.,gain)-.5-.5*burden/.01)
    assert (value[:,0,:,:2]==0.).all()
    return value


def best(information,total):
    eligible=(information>information[:,:1]+.01)&(total>total[:,:1]+.01)
    eligible[:,0]=True
    return np.where(eligible,total,-np.inf).argmax(1)


def screen(x,design):
    n=len(x["prior"])
    assert set(x)=={"trajectory","mean","end","prior","amplitude","current"}
    mean=x["mean"].astype("d").reshape(n,7,2,24)
    diff=mean[:,:,0]-mean[:,:,1]
    center=mean.mean(2)+design["center"][None]
    weights=np.einsum('nij,bnj->bni',design["precision"],diff)
    d=np.sqrt((diff*weights).sum(2).clip(min=0.))
    prior=x["prior"].astype("d")[:,None]
    util=payoff(x)
    out=rules.expected(util,prior,d)
    ideal=out["prior_value"]
    direct=out["common"]
    # Coarsen L to sign only. Even a noiseless, cost-free bit cannot beat the full observation.
    a=ndtr(.5*d)[...,None]
    e,f=util[:,:,0]*prior[...,None],util[:,:,1]*(1.-prior[...,None])
    bit=(a*e+(1.-a)*f).max(2)+((1.-a)*e+a*f).max(2)
    assert (bit>=direct-1.e-9).all()and(bit<=ideal+1.e-9).all()
    chosen=best(out["information"],ideal)
    choice=np.column_stack([chosen,np.zeros(n,int),direct.argmax(1),ideal.argmax(1),d.argmax(1),
                             FLIP[chosen],best(bit-direct,bit),np.tile(np.arange(1,7),(n,1))])
    assert choice.shape==(n,len(ROUTES))
    return dict(**out,which=choice,bit_value=bit,separation=d,center=center,weights=weights,
                prior=prior,utility=util,amplitude=x["amplitude"],state=x["end"])


def read_more(plan,received):
    n=len(received)
    assert received.shape==(n,7,8,3)
    y=received.reshape(n,7,24)
    llr=((y-plan["center"])*plan["weights"]).sum(-1)
    post=rules.update(plan["prior"],llr)
    r=np.broadcast_to(plan["prior"],(n,7))
    mass=np.stack((r,post),2)
    j=rules.choose(plan["utility"][:,:,None],mass)
    assert j.shape==(n,7,2) and not (j==1).any()
    states=plan["state"]
    w=mass[...,None]
    pred=w*states[:,:,None,0]+(1.-w)*states[:,:,None,1]
    return dict(index=j,ratio=llr,mass=mass,forecast=pred,external=mass*plan["amplitude"][:,None,None])


def files(tag,k,step):
    assert k in NAMES and step in (1,2)
    f=D/("decision"if step==1 else "reply")/f"stage{step}_{tag}_{k}.npz"
    return [f,f.with_suffix(".json")]


def signature(tag,step):
    return dict(source=source(),tag=tag,step=step,channel=sha(COV),
         first=sha(FIRST)if step==2 else None,observations=sha(truth.prefix(tag)[-1])if step==2 else None)


def stage(tag,step):
    assert tag in TEST
    seal=signature(tag,step)
    rx=truth.observed(tag) if step==2 else None
    for name in NAMES:
        if step==1:
            model="pair"if name=="sensor"else name
            x=worlds.fetch(tag,model)
            ans=screen(x,channel(name,TASKS[tag]))
            if name=="single":
                assert not ans["separation"].any()and not ans["which"][:,0].any()
        else:
            ans=read_more(fetch(tag,name,1),rx)
        f,r=files(tag,name,step)
        save(f,**ans)
        write(r,dict(name=name,signature=seal,result=sha(f)))
    assert signature(tag,step)==seal
    print(tag,step,flush=True)


def lock(step):
    all_rows={}
    for tag in TEST:
        for name in NAMES:
            f,r=files(tag,name,step)
            assert read(r)==dict(name=name,signature=signature(tag,step),result=sha(f))
            all_rows[r.name]=sha(r)
    assert len(all_rows)==72
    write(FIRST if step==1 else SECOND,dict(records=all_rows,step=step,channel=sha(COV),
         source=source(),routes=ROUTES,parents=6144,policy_names=NAMES))
    print("locked",step,len(all_rows),flush=True)


def fetch(tag,name,step):
    f,r=files(tag,name,step)
    index=read(FIRST if step==1 else SECOND)
    assert index["source"]==source() and index["records"][r.name]==sha(r)
    assert read(r)==dict(name=name,signature=signature(tag,step),result=sha(f))
    return load(f)


def pilot():
    rx=truth.observed(PILOT)
    rows=[]
    for m in MODELS:
        x=load(worlds.files(PILOT,m)[0])
        # Pilot data exercise the code only. The official channel is learned on CAL.
        design=covariance(residuals(x,rx))
        for key,channel_ in (("pilot",design),("sensor",sensor())):
            p=screen(x,channel_)
            v=read_more(p,rx)
            old=read_more(p,rx*0.)
            np.testing.assert_array_equal(old["index"][:,:,0],v["index"][:,:,0])
            np.testing.assert_array_equal(old["forecast"][:,:,0],v["forecast"][:,:,0])
            assert (p["prior_value"]>=p["common"]-1.e-12).all()
            if m=="single":
                assert not p["information"].any() and not p["separation"].any()
                np.testing.assert_array_equal(v["mass"][:,:,0],v["mass"][:,:,1])
                np.testing.assert_array_equal(v["index"][:,:,0],v["index"][:,:,1])
            # Check the LLR numerically against two quadratic form evaluations.
            residual=rx.reshape(len(rx),7,24)-p["center"]
            delta=x["mean"].astype("d").reshape(len(rx),7,2,24)
            h=.5*(delta[:,:,0]-delta[:,:,1])
            quad=lambda a:np.einsum("bki,kij,bkj->bk",a,channel_["precision"],a)
            gap=float(abs(v["ratio"]-.5*(quad(residual+h)-quad(residual-h))).max())
            assert gap<1.e-7,gap
            rows.append(dict(model=m,scale=key,ratio_max_error=gap,entries=int(np.prod(v["ratio"].shape))))
            if key=="pilot":
                save(files(PILOT,m,1)[0],**p)
                save(files(PILOT,m,2)[0],**v)
            elif m=="pair":
                save(files(PILOT,"sensor",1)[0],**p)
                save(files(PILOT,"sensor",2)[0],**v)
    write(D/"report/dual_policy_pilot.json",dict(checks=rows,source=source()))
    print(len(rows),max(r["ratio_max_error"]for r in rows))


if __name__=="__main__":
    mode=sys.argv[1]
    if mode=="pilot":
        pilot()
    elif mode=="channel":
        train_channel()
    elif mode=="lock":
        lock(int(sys.argv[2]))
    elif mode=="stage":
        stage(sys.argv[2],int(sys.argv[3]))
    else:
        raise ValueError(mode)
