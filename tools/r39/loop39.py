"""Counterfactual execution. The policy never receives a teacher state."""
from base39 import *
import torch as t
import online39 as gate
from online39 import core, prior, older, search, laws, sim, Stream, CLOCK, LEARNED, LINE, fc
from forecast39 import data, subset, tensor
from program_predict38 import profile
import program_replay38 as replay
import control_audit38 as audit

C=OUT/"loop"
C.mkdir(exist_ok=True)
METRICS=("qualified_mrad","gain_mrad","bad","harm","changed")
CONDITIONS=[(m,"common")for m in LINE]+[(m,"sample")for m in LINE]
NATIVE=tuple(m for m in LINE if m not in ("M_neural","hot"))
CONDITIONS+=[(m,r)for r in ("native","guard")for m in NATIVE]
CONDITIONS+=[(m,r)for r in ("strict15","selected")for m in core.METHODS]
assert len(CONDITIONS)==80


def source():
    return {**fc.source(), **prior.source(), **signed(__file__,gate.__file__,replay.__file__,
                            sim.__file__,audit.__file__,older.score.__file__)}


def decision_check(record,active,rule):
    p,d,q=record["plans"],record["forecast"],record["probability"]
    assert np.array_equal(p[:,0],active)
    assert (p[:,:,0]==active[:,:1]).all()
    risk=d[:,:,1:]
    width=4 if rule in ("sample","common")else 8
    epsilon=1.e-7+(.01 if rule.startswith("review")else 0.)
    limit=1. if rule in ("common","sample","native") else (.15 if rule=="guard"else int(rule[-2:])/100)
    allowed=(risk[:,:,:width].max(-1)<=epsilon)&(d[:,:,0]>.01)&(q<=np.float32(limit))
    allowed[:,0]=True
    np.testing.assert_array_equal(allowed,record["allowed"])
    rank=np.where(allowed,d[:,:,0],0.)
    rank[:,0]=0.
    ix=rank.argmax(1)
    np.testing.assert_array_equal(ix,record["choice"])
    np.testing.assert_array_equal(record["action"],p[np.arange(len(ix)),ix])


@t.inference_mode()
def execute(m,model,rule,heads,kind,v,h,pilot=False):
    n=len(v["cmd"])
    plant=older.score.start(v,h)
    history=older.legal(v)
    dev=Stream(m,model)
    actual=[]
    plans=[]
    choices=[]
    valid=[]
    effects=[]
    risks=[]
    active=np.zeros((n,20),"f")
    for j,(start,end) in enumerate(zip(CLOCK,(4,8,12,20),strict=True)):
        dev.observe(history,check=pilot)
        before=active.copy()
        chosen=dev.decide(v["ref"][:,start:20],before[:,start:],rule,heads,check=pilot)
        decision_check(chosen,before[:,start:],rule)
        active[:,start:]=chosen["action"]
        np.testing.assert_array_equal(active[:,:start+1],before[:,:start+1])
        reject=chosen["choice"]==0
        np.testing.assert_array_equal(active[reject],before[reject])
        plans.append(active.copy())
        choices.append(chosen["choice"].astype("i"))
        valid.append(chosen["allowed"].sum(1)-1)
        branch=np.arange(n),chosen["choice"]
        effects.append(chosen["forecast"][branch])
        risks.append(chosen["probability"][branch])
        x,obs,plant=older.score.execute(kind,v,h,laws.CONTINUE,active[:,start:end],start,plant)
        actual.append(x)
        history=older.advance(history,x,obs)
    return dict(trace=np.concatenate(actual,axis=1),plans=np.stack(plans,1),choice=np.stack(choices,1),
        count=np.stack(valid,1).astype("i"),effect=np.stack(effects,1),risk=np.stack(risks,1))


def trials(m,nets,rule,heads,tag,kind,v,h):
    idx=data.u.assign(tag)
    assert np.array_equal(idx[::2],idx[1::2])
    n=len(idx)
    assert n==len(v["cmd"])
    result={}
    for seed,model in nets.items():
        rows=np.arange(n)if not seed else np.flatnonzero(idx==seed)
        if not rows.size:
            continue
        outputs=execute(m,model,rule,heads,kind,subset(v,rows),subset(h,rows))
        for k,a in outputs.items():
            if k not in result:
                result[k]=np.empty((n,*a.shape[1:]),a.dtype)
            result[k][rows]=a
    if data.SPEC[tag][3]=="future":
        event=h["z"][1::2,16]-160
        blind=np.arange(20)[None,:]<=event[:,None]
        x=result["trace"][:,:,0]
        np.testing.assert_array_equal(x[::2][blind],x[1::2][blind])
        np.testing.assert_array_equal(result["plans"][::2,0],result["plans"][1::2,0])
    return result


def validate(kind,v,h,a,dev=None):
    if dev is None:
        dev=replay.baseline(kind,v,h)
    base,cost=dev
    chain=replay.replay(kind,v,h,a["plans"])
    np.testing.assert_array_equal(a["trace"],chain[:,-1])
    previous=base
    first=[]
    for j,tick in enumerate(CLOCK):
        now=chain[:,j]
        np.testing.assert_array_equal(previous[:,:tick+1],now[:,:tick+1])
        mask=abs(now[:,:,0]-previous[:,:,0])>sim.EPS
        first.append(np.where(mask.any(-1),mask.argmax(1),-1))
        previous=now
    ref=v["ref"][:,:20].astype("d")
    result=sim.costs(chain,ref,h["past"])
    for j in range(4):
        np.testing.assert_allclose(result[:,j],audit.recompute(chain[:,j],h["past"],ref),rtol=0.,atol=1.e-9)
    diff=result-cost[:,None]
    diff[...,0]*=-1.
    marginal=np.diff(diff,axis=1,prepend=np.zeros_like(diff[:,:1]))
    np.testing.assert_allclose(marginal.sum(1),diff[:,-1],rtol=0.,atol=1.e-10)
    changed=(abs(chain[...,0]-base[:,None,:,0])>sim.EPS).any(-1)
    return dict(base=cost,change=diff,command=chain[:,-1,:,0].copy(),active=changed,
                first=np.stack(first,1).astype("i"),**{k:b for k,b in a.items()if k!="trace"})


def targets(role,m,rule,tag):
    sub=C/role
    sub.mkdir(exist_ok=True)
    f=sub/f"{m}_{rule}_{tag}.npz"
    return f,f.with_suffix(".json")


def codes(role,rule):
    if role in ("select","review"):
        if role=="review":
            assert read(C/"selected.json")["rule"]==rule
        return rule
    assert role=="control"
    locked=read(C/"review.json")
    assert locked["choice"]==sha(C/"selected.json")
    return read(C/"selected.json")["rule"] if rule=="selected"else rule


def run(role,m,rule,tags):
    fc.setup()
    assert read(core.MODELS/"locked.json")["weights"]
    assert read(OUT/"audit/online_check.json")["source"]==source()
    use=codes(role,rule)
    if role=="control":
        assert (m,rule)in CONDITIONS
    else:
        assert m=="joint"and use in LEARNED and role in ("select","review")
    weights={str(s):fc.fingerprint(m,s)for s in fc.seeds(m)}
    nets={s:fc.network(m,s)for s in fc.seeds(m)}
    heads=prior.swap.gate() if use=="guard"else None
    for tag in tags:
        assert tag in dict(select=data.CAL[:4],review=data.CAL[4:],control=data.LOOP)[role]
        f,p=targets(role,m,rule,tag)
        meta=dict(source=source(),weights=weights,tag=tag,input=sha(data.files(tag)[2]),use=use,
            split=sha(data.ROOT/"split.json"),fit=sha(core.MODELS/"locked.json"),
            old_head=sha(prior.risk.ROOT/"fitted.json")if use=="guard" else None)
        if p.exists():
            assert read(p)==dict(meta,file=sha(f))
            continue
        v,h=data.data(tag),data.data(tag,True)
        out=[]
        for i,k in enumerate(data.kinds(tag)):
            a,b=profile(v,i),profile(h,i)
            if role=="control"and rule=="selected"and use=="strict15":
                g,r=targets(role,m,"strict15",tag)
                assert read(r)["file"]==sha(g)
                out.append(profile(load(g),i))
                continue
            issued=trials(m,nets,use,heads,tag,k,a,b)
            out.append(validate(k,a,b,issued))
        save(f,**{k:np.stack([x[k]for x in out])for k in out[0]})
        write(p,dict(meta,file=sha(f)))
        print(role,m,rule,tag,flush=True)


def get(role,m,rule,tag):
    f,p=targets(role,m,rule,tag)
    meta=read(p)
    assert meta["input"]==sha(data.files(tag)[2]) and meta["file"]==sha(f) and meta["source"]==source()
    return load(f)


@t.inference_mode()
def pilot():
    fc.setup()
    tag=data.PILOT
    v0,h0=data.data(tag),data.data(tag,True)
    v,h=[subset(profile(x,3),slice(0,12))for x in (v0,h0)]
    kind="jitter"
    heads=prior.swap.gate()
    dev=replay.baseline(kind,v,h)
    outputs=[]
    for m in LINE:
        model=fc.network(m,fc.seeds(m)[0],True)
        tests=["common","sample"]
        if m in NATIVE:
            tests.extend(("native","guard"))
        if m in core.METHODS:
            tests.extend(("strict15","review25"))
        for code in tests:
            a=execute(m,model,code,heads,kind,v,h,True)
            b=validate(kind,v,h,a,dev)
            if m in ("M_memory","M_neural","U_drive","U_worlds","hot") and code=="sample":
                if m=="M_neural":
                    import same_prefix38
                    old=same_prefix38.episode("M","neural",model,v,h,kind)
                else:
                    old=prior.episode(fc.trained(m),model,"direction",None,v,h,kind)
                np.testing.assert_array_equal(a["trace"],old["trace"])
                np.testing.assert_array_equal(a["plans"],old["plans"])
            outputs.append(dict(model=m,policy=code,arms=len(v["cmd"]),active=int(b["active"][:,-1].sum())))
            print(m,code,outputs[-1]["active"],flush=True)
    assert len(outputs)==80
    write(OUT/"audit/online_check.json",dict(source=source(),paths=outputs))


if __name__=="__main__":
    if sys.argv[1]=="pilot":
        pilot()
    else:
        run(*sys.argv[1:4],sys.argv[4:])
