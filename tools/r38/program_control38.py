"""Execute legal plans against hidden U plants. Evaluation of trajectories is deliberately separate."""
import sys,time
import numpy as np
import torch as t
from core38 import D,DOC,SRC,SEEDS,sha,read,load,save,write,signed
import program_predict38 as pred
import program_score38 as score
import program_data38 as plant
from program_data38 import U,S,LOOP,KINDS,PILOT
import latent_planner38 as p
import latent_swap38 as swap
import latent_risk_fit38 as risk
import laws37 as laws

C=U/"control"
MODELS=(*pred.model.METHODS,*pred.OLD)
PHYSICAL=(*pred.model.METHODS[:-1],"original")
TESTS={"fixed":MODELS,"direction":MODELS,"native":PHYSICAL,"guard":PHYSICAL}
JOBS=tuple((rule,m)for rule,methods in TESTS.items()for m in methods)
ORDERS=(0,4,8,12)
LOCK=C/"locked.json"
LAG=1


def source():
    return {**signed(__file__,score.__file__,swap.__file__,risk.__file__,p.old.ctrl.__file__),
            **p.code(),**pred.source()}


def sign(m):
    return dict(weights={str(s):pred.checkpoint(m,s)for s in SEEDS},version=source(),
            risk=sha(risk.ROOT/"fitted.json"),choice=sha(risk.ROOT/"selected.json"),
            split=sha(S/"split.json"),predict=sha(pred.LOCK))


def subset(x,index):
    return {k:v[index] for k,v in x.items()}


def legal(v):
    return {k:x for k,x in v.items()if k.startswith("fit_") or k in ("cmd","packet")}


class Snapshot:
    # The reused grid operation only depends on the shape of a native physics trajectory.
    name="belief"
    grid=p.Snapshot.grid

    def __init__(self,m,model,history):
        assert all(k in ("cmd","packet") or k.startswith("fit_")for k in history)
        if m in pred.OLD:
            history={**history,**pred.carrier(history)}
        self.m,self.model=m,model
        self.state,_=pred.histories(m,model,history)
        self.prev=p.tensor(history["cmd"][:,-1])
        self.y=p.tensor(history["packet"][:,-1])

    def query(self,goal,choices):
        coeff=laws.config((laws.CONTINUE,)*choices.size(1),goal.device)
        w,path=pred.advance(self.m,self.model,self.state,self.prev,self.y,goal,choices,coeff)
        return path,w


def chance(panel,heads):
    plans,gain,sample,w,grid,gw,path=panel
    n,k,h=plans.shape
    x=t.cat([(gain*w[:,None]).sum(2,keepdim=True),
             (10.*sample*w[:,None,:,None]).sum(2),(10.*grid*gw[:,None,:,None]).sum(2),
             gain.new_full((n,k,1),h/20.),gain.new_zeros((n,k,risk.WIDTH-10))],-1)
    return t.stack([heads["mean_"+key](x).sigmoid()for key in risk.HEADS]).amax((0,3))


@t.inference_mode()
def select(m,model,rule,heads,history,goal,active,check=False):
    assert m in TESTS[rule]
    observer=Snapshot(m,model,history)
    mode="sample" if rule in ("fixed","direction")else "native"
    menu="fixed" if rule=="fixed" else "mean_dir"
    panel=p.features(observer,goal,active,LAG,menu,mode,check)
    riskval=chance(panel,heads)if rule=="guard"else t.zeros_like(panel[1][:,:,0])
    proposed,info,delta=p.decision(panel,allow=riskval<=.15)
    prob=riskval.cpu().numpy()
    valid=((delta[:,:,1:]<=p.sim.EPS).all(2)&(delta[:,:,0]>.01)&(prob<=.15))
    valid[:,0]=True
    np.testing.assert_array_equal(valid.sum(1)-1,info[:,1])
    rank=np.where(valid,delta[:,:,0],-np.inf)
    rank[:,0]=0.
    np.testing.assert_array_equal(np.argmax(rank,axis=1),info[:,0])
    np.testing.assert_array_equal(proposed[:,:LAG],active[:,:LAG])
    assert np.isfinite(prob).all() and np.isfinite(delta).all()
    if check:
        ref=swap.filter_mean(panel,goal.shape[1],heads)if rule=="guard"else p.decision(panel)
        for a,b in zip(ref,(proposed,info,delta),strict=True):
            np.testing.assert_array_equal(a,b)
    return proposed,info,valid,prob,delta


def advance(history,x,y):
    return {**history,"cmd":np.concatenate([history["cmd"],x[...,0]],1),
            "packet":np.concatenate([history["packet"],y],1)}


def episode(m,model,rule,heads,v,h,kind,check=False):
    state=score.start(v,h)
    history=legal(v)
    plan=np.zeros((len(v["cmd"]),20),"f")
    trace,decisions,plans,allowed,risks,forecasts=[],[],[],[],[],[]
    for tick,end in zip(ORDERS,(4,8,12,20),strict=True):
        active=plan[:,tick:].copy()
        a,info,ok,pr,delta=select(m,model,rule,heads,history,v["ref"][:,tick:20],active,check)
        plan[:,tick:]=a
        plans.append(plan.copy())
        decisions.append(info)
        allowed.append(ok)
        risks.append(pr)
        forecasts.append(delta)
        x,ob,state=score.execute(kind,v,h,laws.CONTINUE,plan[:,tick:end],tick,state)
        history=advance(history,x,ob)
        trace.append(x)
    return dict(trace=np.concatenate(trace,1),plans=np.stack(plans,1),decision=np.stack(decisions,1),
                allowed=np.stack(allowed,1),risk=np.stack(risks,1),forecast=np.stack(forecasts,1))


def execute(m,nets,rule,heads,tag,kind,v,h):
    which=plant.assign(tag)
    result={}
    assert len(which)==1024 and np.array_equal(which[::2],which[1::2])
    for seed in SEEDS:
        idx=np.flatnonzero(which==seed)
        r=episode(m,nets[seed],rule,heads,subset(v,idx),subset(h,idx),kind)
        for k,b in r.items():
            if k not in result:
                result[k]=np.empty((len(which),*b.shape[1:]),b.dtype)
            result[k][idx]=b
    assert np.isin(which,SEEDS).all()
    if tag=="up_loop_late":
        event=h["z"][1::2,16]-160
        prefix=np.arange(20)[None]<=event[:,None]
        np.testing.assert_array_equal(result["trace"][::2,:,0][prefix],result["trace"][1::2,:,0][prefix])
        np.testing.assert_array_equal(result["decision"][::2,0,0],result["decision"][1::2,0,0])
    return result


def path(rule,m,tag,kind):
    return C/f"{rule}_{m}_{tag}_{kind}.npz"


def record(rule,m):
    return C/f"{rule}_{m}.json"


def pilot_case():
    z,u,b,ref,n,*_=plant.basic.design(PILOT)
    dev=plant.devices(PILOT,z,"standard")
    x,y,_,_=plant.simulate("standard",dev,u)
    q=np.arange(256).reshape(-1,4)[:,:2].flatten()
    idx=np.repeat(np.arange(4),2)
    v=subset(plant.data(PILOT),q)
    h=dict(z=dev,x=x,noise=n[:,160:],past=y[:,:,:6].astype("f"))
    np.testing.assert_array_equal(plant.basic.ref.receive(y,n[:,:160]),v["packet"])
    return subset(v,idx),subset(h,idx)


def pilot():
    pred.setup()
    heads=swap.gate()
    v,h=pilot_case()
    modes={}
    for m in (*MODELS,"original"):
        t.manual_seed(6101)
        net=pred.fetch(m,6101) if m in pred.OLD else pred.model.Joint(pred.base(m)).eval().cuda()
        for r,k in JOBS:
            if k!=m:
                continue
            z=episode(m,net,r,heads,v,h,"standard",True)
            x=score.execute("standard",v,h,laws.CONTINUE,z["plans"][:,-1],0,score.start(v,h))[0]
            np.testing.assert_array_equal(x,z["trace"])
            for name,b in z.items():
                np.testing.assert_array_equal(b[::2],b[1::2])
            modes[r+"_"+m]=len(x)
            print(m,r,"ok",flush=True)
    assert len(modes)==28
    write(S/"control_pilot.json",dict(source=source(),laws=list(laws.CONTINUE),jobs=modes))


def run(rule,m):
    assert (rule,m)in JOBS
    assert read(S/"control_pilot.json")["source"]==source()
    pred.setup()
    heads=swap.gate()
    nets={s:pred.fetch(m,s)for s in SEEDS}
    before=sign(m)
    inventory={}
    for tag in LOOP:
        v=plant.data(tag)
        h=plant.data(tag,True)
        for j,kind in enumerate(KINDS):
            start=time.monotonic()
            f=path(rule,m,tag,kind)
            b=f.with_suffix(".json")
            if not b.exists():
                r=execute(m,nets,rule,heads,tag,kind,pred.profile(v,j),pred.profile(h,j))
                save(f,**r)
                write(b,dict(source=before,hash=sha(f),seconds=time.monotonic()-start,
                      dataset=sha(plant.filenames(tag)[2]),arms=len(r["trace"])))
            rec=read(b)
            assert rec["source"]==before and rec["hash"]==sha(f)
            assert rec["dataset"]==sha(plant.filenames(tag)[2]) and rec["arms"]==1024
            inventory[b.name]=sha(b)
            print(rule,m,tag,kind,len(inventory),round(rec["seconds"],2),flush=True)
    assert before==sign(m)
    write(record(rule,m),dict(source=before,files=inventory))


def lock():
    records={}
    for rule,m in JOBS:
        f=record(rule,m)
        a=read(f)
        assert a["source"]==sign(m) and len(a["files"])==16
        for tag in LOOP:
            for k in KINDS:
                u=path(rule,m,tag,k)
                b=u.with_suffix(".json")
                assert sha(b)==a["files"][b.name]
                assert read(b)["hash"]==sha(u) and read(b)["source"]==a["source"]
        records[f.name]=sha(f)
    write(LOCK,dict(files=records,parents=2048,arms=1024*16*len(JOBS),requests=4096*16*len(JOBS),
                    families={k:list(v)for k,v in TESTS.items()},source=source()))
    print(len(records),len(records)*16,flush=True)


if __name__=="__main__":
    if sys.argv[1]=="pilot":
        pilot()
    elif sys.argv[1]=="lock":
        lock()
    else:
        run(*sys.argv[1:])
