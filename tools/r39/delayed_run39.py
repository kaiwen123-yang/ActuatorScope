"""Decide when to intervene without access to actual future labels. One admission or a running budget."""
from base39 import *
import torch as t
import delayed_data39 as data
import loop39 as prior
from delayed_data39 import D,SPEC,PILOT,CAL,TEST,KINDS,u
from loop39 import fc,Stream,CLOCK,older,profile,replay,sim,core,laws,subset,tensor

CANDIDATES=tuple((mode,delay,level)for level in (3,10,30,80)for delay in (0,4,8,12)
                 for mode in (("once",)if delay==12 else ("once","budget")))
MAIN=("selected","strict03","strict15","review40","early_once","early_budget","fresh","mask",
       "neural","direct","single","reset","nodiff","separate")
assert len(CANDIDATES)==28 and len(MAIN)==14
CHOOSE=D/"select/frozen.json"
REVIEW=D/"review/check.json"


def code(c):
    m,d,l=c
    return f"{m}_{d}_{l:03d}"


def candidate(name):
    return next(c for c in CANDIDATES if name==code(c))


def signature():
    return {**prior.source(),**data.signature(),**signed(__file__,SRC/"delayed_data39.py")}


def resolve(role,name):
    if role=="select":
        return "joint",candidate(name),False
    choice=tuple(read(CHOOSE)["candidate"])
    if role=="review":
        return "joint",choice,False
    assert role=="loop"and name in MAIN
    mode,delay,a=choice
    assert read(REVIEW)["choice"]==sha(CHOOSE)
    if name in ("strict03","strict15","review40"):
        return "joint",("review"if name=="review40"else "refresh",0,int(name[-2:])*10),False
    if name in ("early_once","early_budget"):
        return "joint",(name[6:],0,a),False
    if name=="fresh":
        return "joint",("refresh",delay,a),False
    if name in ("selected","mask"):
        return "joint",choice,name=="mask"
    return name,choice,False


def files(role,name,tag):
    f=D/role/f"{name}_{tag}.npz"
    return f,f.with_suffix(".json")


def admit(agent,goal,old,remaining,mode,used):
    plans,d,p=agent.panel(goal,old,"strict15")
    actions,forecast,risk=[v.cpu().numpy()for v in (plans,d,p)]
    assert all(np.isfinite(v).all()for v in (actions,forecast,risk))
    assert (risk>=0.).all()and(risk<=1.).all()
    allowed=(forecast[:,:,0]>.01)&(forecast[:,:,1:]<=sim.EPS+(.01 if mode=="review"else 0.)).all(-1)
    allowed&=risk<=remaining[:,None].astype("f")
    if mode=="once":
        allowed[used]=False
    allowed[:,0]=True
    top=np.where(allowed,forecast[:,:,0],-np.inf)
    top[:,0]=0.
    pick=top.argmax(1)
    ix=np.arange(len(pick)),pick
    return actions[ix],pick,np.where(pick==0,0.,risk[ix]).astype("d")


@t.inference_mode()
def episode(model,m,cfg,mask,kind,v,h,check=False):
    gate,begin,threshold=cfg
    n=len(v["cmd"])
    budget=threshold/1000.
    active=np.zeros((n,20),"f")
    charged=np.zeros(n)
    actor=Stream(m,model)
    plant=older.score.start(v,h)
    history=older.legal(v)
    actions=[]
    trajectories=[]
    choices=[]
    paid=[]
    shadow=None
    for cut,end in zip(CLOCK,(4,8,12,20),strict=True):
        actor.observe(history,check=check)
        if mask and cut==0 and begin:
            assert m=="joint"
            shadow=fc.center(actor.state)[1],actor.last
        if cut>=begin:
            residual=(budget-charged).clip(min=0.) if gate=="budget"else np.full(n,budget)
            used=np.any(np.array(choices)>0,axis=0)if choices else np.zeros(n,bool)
            old=active[:,cut:].copy()
            chosen,pick,price=admit(actor,v["ref"][:,cut:],old,residual,gate,used)
            np.testing.assert_array_equal(chosen[:,0],old[:,0])
            np.testing.assert_array_equal(chosen[pick==0],old[pick==0])
            active[:,cut:]=chosen
            charged+=price
        else:
            pick=np.zeros(n,int)
            price=np.zeros(n)
        a,y,plant=older.score.execute(kind,v,h,laws.CONTINUE,active[:,cut:end],cut,plant)
        if mask and end<=begin:
            assert shadow is not None
            # Commands already issued by the unmodified low-level loop are always known.
            issued=np.column_stack([q[...,0]for q in (*trajectories,a)])
            q=core.servo39.dyn.solve(shadow[0],shadow[1],tensor(issued)[:,None])[:,0,0,cut:end,1:4]
            y=((q/actor.model.resolution).round()*actor.model.resolution).cpu().numpy().astype("d")
        history=older.advance(history,a,y)
        choices.append(pick.astype("i"))
        paid.append(price)
        trajectories.append(a)
        actions.append(active.copy())
    picks=np.stack(choices,1)
    assert not picks[:,np.array(CLOCK)<begin].any()
    if gate=="once":
        assert ((picks!=0).sum(1)<=1).all()
    if gate in ("once","budget"):
        assert (charged<=budget+1.e-7).all()
    return dict(trace=np.concatenate(trajectories,1),plans=np.stack(actions,1),
             choice=picks,paid=np.stack(paid,1))


def run_one(m,nets,configuration,masked,tag,kind,v,h):
    labels=u.assign(tag)
    expected={}
    for seed,net in nets.items():
        index=np.flatnonzero(labels==seed)
        if not len(index):
            continue
        record=episode(net,m,configuration,masked,kind,subset(v,index),subset(h,index))
        for key,value in record.items():
            if key not in expected:
                expected[key]=np.empty((len(labels),*value.shape[1:]),value.dtype)
            expected[key][index]=value
    assert len(labels)==len(v["cmd"])and np.array_equal(labels[::2],labels[1::2])
    if SPEC[tag][3]=="future":
        when=h["z"][1::2,16]-160
        same=np.arange(20)[None]<=when[:,None]
        command=expected["trace"][...,0]
        np.testing.assert_array_equal(command[::2][same],command[1::2][same])
        np.testing.assert_array_equal(expected["plans"][::2,0],expected["plans"][1::2,0])
    return expected


def score(kind,v,h,output):
    ref=v["ref"].astype("d")
    ordinary,price=replay.baseline(kind,v,h)
    trace=output["trace"]
    plans=output["plans"]
    assert not plans[:,:,0].any()
    for j,k in enumerate(CLOCK[1:],start=1):
        np.testing.assert_array_equal(plans[:,j,:k+1],plans[:,j-1,:k+1])
    final=replay.replay(kind,v,h,plans[:,-1:])[:,0]
    np.testing.assert_array_equal(trace,final)
    truth=sim.costs(trace[:,None],ref,h["past"])[:,0]
    np.testing.assert_allclose(truth,prior.audit.recompute(trace,h["past"],ref),rtol=0.,atol=1.e-9)
    change=truth-price
    change[:,0]*=-1.
    sent=abs(trace[...,0]-ordinary[...,0])>sim.EPS
    first=np.where(sent.any(1),sent.argmax(1),-1)
    assert not sent[:,0].any()
    return dict(change=change,active=sent.any(1),first=first,plan=plans[:,-1],command=trace[...,0],
          base=price,choice=output["choice"],paid=output["paid"])


def run(role,name,tags):
    fc.setup()
    m,rule,mask=resolve(role,name)
    nets={s:core.fetch(m,s)for s in SEEDS}
    for tag in tags:
        assert tag in {"select":CAL[:4],"review":CAL[4:],"loop":TEST}[role]
        assert read(data.LOCK)["groups"][tag]["sha"]==sha(data.files(tag)[-1])
        a,b=data.get(tag),data.get(tag,True)
        batch=[]
        for j,k in enumerate(data.kinds(tag)):
            v,h=profile(a,j),profile(b,j)
            out=run_one(m,nets,rule,mask,tag,k,v,h)
            q=score(k,v,h,out)
            assert not (q["first"][q["active"]]<=rule[1]).any()
            batch.append(q)
        f,r=files(role,name,tag)
        save(f,**{k:np.stack([w[k]for w in batch])for k in batch[0]})
        write(r,dict(method=m,role=role,subject=name,parameters=rule,masked=mask,tag=tag,source=signature(),
             data=sha(data.files(tag)[2]),saved=sha(f),fit=sha(core.MODELS/"locked.json"),
             selector=sha(CHOOSE)if role!="select"else None,review=sha(REVIEW)if role=="loop"else None))
        print(role,name,tag,flush=True)


def get(role,name,tag):
    f,r=files(role,name,tag)
    a=read(r)
    assert a["source"]==signature()and a["saved"]==sha(f)and a["data"]==sha(data.files(tag)[-1])
    assert a["fit"]==sha(core.MODELS/"locked.json")
    m,rule,flag=resolve(role,name)
    assert a["parameters"]==list(rule) and m==a["method"]and flag==a["masked"]
    if role!="select":
        assert a["selector"]==sha(CHOOSE)
    if role=="loop":
        assert a["review"]==sha(REVIEW)
    return load(f)


def pilot():
    fc.setup()
    v,h=data.get(PILOT),data.get(PILOT,True)
    act=core.fetch("joint",6101)
    take=lambda x:subset(profile(x,3),slice(0,12))
    view,truth=take(v),take(h)
    base=[]
    for rule in ("strict03","strict15","review40"):
        a=prior.execute("joint",act,rule,None,"jitter",view,truth)
        cfg=("refresh"if rule.startswith("strict")else "review",0,int(rule[-2:])*10)
        new=episode(act,"joint",cfg,False,"jitter",view,truth,True)
        for k in ("trace","plans","choice"):
            np.testing.assert_array_equal(a[k],new[k])
        base.append(rule)
    results=[]
    for config in CANDIDATES:
        out=episode(act,"joint",config,False,"jitter",view,truth,True)
        scores=score("jitter",view,truth,out)
        same=prior.validate("jitter",view,truth,out)
        np.testing.assert_array_equal(scores["change"],same["change"][:,-1])
        np.testing.assert_array_equal(scores["active"],same["active"][:,-1])
        if config[1]>0 and config[0]=="once"and config[-1]==30:
            x=episode(act,"joint",config,True,"jitter",view,truth,True)
            np.testing.assert_array_equal(x["trace"][:,:config[1]+1],out["trace"][:,:config[1]+1])
        results.append(dict(rule=code(config),rows=len(view["cmd"]),triggers=int(scores["active"].sum())))
        print(results[-1],flush=True)
    write(D/"report/delay_pilot.json",dict(wave=base,conditions=results,source=signature(),
               root=sha(data.files(PILOT)[2]),checked_history_count=6))


if __name__=="__main__":
    if sys.argv[1]=="pilot":
        pilot()
    else:
        run(sys.argv[1],sys.argv[2],sys.argv[3:])
