"""Reuse K4's exact inference order and assigned seed. Compact signed pre-decision records only."""
from base39 import *
import repeat_data39 as data
from repeat_data39 import ROOT,R,policy,d,u,KEY
from jobs39 import job,run
import torch as t

pr=policy.pr
learn=policy.learn
STAGE="exam"
METHODS=(*policy.POLICIES,"signed")
B=pr.OPTIONS
C=pr.PHASE.index("reverse")
CHECK=R/"repeat_pilot.json"
SEAL=ROOT/"decisions/precommitted.json"
STATIC=[Path(q.__file__)for q in (data,policy,pr,learn,d)]
REQUIRED=(pr.train.LOCK,pr.fit.LOCK,pr.prev.LOCK,learn.LOCK,policy.SELECT,policy.REVIEW)


def source():
    return {**policy.source(),**data.source(),**signed(__file__,*STATIC)}


def files(k):
    return ROOT/"decisions"/(k+".npz"),ROOT/"decisions"/(k+".json")


def view(k,regression):
    if regression:
        tag=d.KEY[k]
        observed=d.get(k)
        features=d.features(k)
    else:
        tag=KEY[k]
        observed=data.get(k)
        features=data.features(k)
    assert set(observed)=={"cmd","packet","ref"}and set(features)==set(pr.net.PS)
    stacked=tuple(pr.flatten(a)for a in pr.net.columns(features))
    tape=pr.fit.tape(observed)
    ids=u.assign(tag)
    np.testing.assert_array_equal(ids[::2],ids[1::2])
    equal=np.stack([(observed["packet"][::2,arm,:tick]==observed["packet"][1::2,arm,:tick]).all((1,2))
        for arm,tick in d.CUTS])
    return features,stacked,tape,ids,equal


@t.inference_mode()
def forecast(m,actors,stacked,tape,ids,same):
    n=len(ids)
    check=np.zeros(n*3,int)
    order=pr.tensor(pr.legacy.labels.menu())
    output={}
    for s,actor in actors.items():
        who=np.flatnonzero(ids[::2]==s)
        take=np.arange(n*3).reshape(-1,6)[who].reshape(-1)
        for j in range(0,len(take),576):
            rows=take[j:j+576]
            check[rows]+=1
            x=tuple(pr.tensor(a[rows])for a in stacked)
            commands=order[None].expand(len(rows),-1,-1).contiguous()
            out=pr.forecast(actor,m,x,pr.tensor(tape[rows]),commands)
            for col,value in out.items():
                v=value.cpu().numpy()
                if col not in output:
                    output[col]=np.empty((3*n,*v.shape[1:]),v.dtype)
                output[col][rows]=v
    assert (check==1).all()
    prepared={k:pr.legacy.rearrange(q)for k,q in output.items()}
    for col,y in prepared.items():
        np.testing.assert_array_equal(y[:,::2][same],y[:,1::2][same],err_msg=col)
    return prepared


def networks():
    assert read(learn.LOCK)["source"]==learn.source()
    assert read(pr.train.LOCK)["source"]==pr.train.source()
    actors={m:{s:pr.get_model(m,s)for s in SEEDS}for m in B}
    heads={m:[learn.unpack(m,s)for s in SEEDS]for m in policy.TYPES}
    return actors,heads


def decide(tag,actors,heads,regression=False):
    feature,*loaded=view(tag,regression)
    comparison=[]
    extra=[]
    main=None
    for name in B:
        y=forecast(name,actors[name],*loaded)
        if regression:
            previous=pr.read_one(tag,name)
            assert set(previous)==set(y)
            for a in previous:
                np.testing.assert_array_equal(y[a],previous[a],err_msg=name+" "+a)
        if name=="arrival":
            main=y
        out=learn.query(heads[name],learn.observed(feature,y,name)).astype("f")
        comparison.append(out[...,:4])
        w=y["weights"][C]
        mean=np.einsum("nawtk,nw->natk",y["motion"][C,:,:,:,:,:2].astype("d"),w.astype("d"))
        extra.append(dict(angle=y["q"][C],force=y["external"][C],motion=mean.astype("f")))
    assert main is not None
    for name in policy.TYPES[len(B):]:
        assert learn.model(name)=="arrival"
        value=learn.query(heads[name],learn.observed(feature,main,name)).astype("f")
        comparison.append(value[...,:4])
    comparison.append(comparison[0])
    costs=np.stack(comparison)
    allowed=policy.limits(STAGE)
    assert (allowed==.20).all()
    pick=policy.gate(costs[:,None],allowed)[:,0]
    if regression:
        ref=policy.choices(tag)
        np.testing.assert_array_equal(pick,ref["actions"][:,0])
        np.testing.assert_array_equal(costs[:-1],ref["scores"])
    index=np.concatenate([pick[:,C],main["picked"][C,None]],0).astype(np.int16)
    same=loaded[-1][C]
    np.testing.assert_array_equal(index[:,::2][:,same],index[:,1::2][:,same])
    assert not (index==1).any()
    return dict(decision=index,**{k:np.stack([x[k]for x in extra])for k in extra[0]},
        risk=costs[:-1,C,:,:,2],qualified=costs[:-1,C,:,:,1],expected=main["expected"][C])


def fixture():
    pr.prev.setup()
    actors,heads=networks()
    previous="at_exam7_onset"
    exact=decide(previous,actors,heads,True)
    pilot=decide(data.PILOT_TAG,actors,heads)
    assert exact["decision"].shape==(21,1024)and pilot["decision"].shape==(21,128)
    f,_=files(data.PILOT_TAG)
    save(f,**pilot)
    write(CHECK,dict(signature=source(),reference=previous,entries=20*3*1024,
        checks=["all_B_fields","all_selected","four_K_signals","history_identity"],
        old=sha(policy.paths(previous)[1]),pilot=sha(f),inputs=sha(data.profiles(data.PILOT_TAG)[1])))
    print("exact 15 forecast sets, 20 policies, three cuts",flush=True)


def circle(k):
    pr.prev.setup()
    actors,heads=networks()
    for tag in data.SETS[k]:
        f,r=files(tag)
        q=decide(tag,actors,heads)
        save(f,**q)
        write(r,dict(source=source(),data=sha(f),input=sha(data.profiles(tag)[1]),models=[sha(q)for q in REQUIRED]))
        print(tag,q["decision"].shape,f.stat().st_size,flush=True)


def lock():
    proofs={}
    for tag in data.TAGS:
        f,r=files(tag)
        assert read(r)==dict(source=source(),data=sha(f),input=sha(data.profiles(tag)[1]),models=[sha(q)for q in REQUIRED])
        proofs[tag]=sha(r)
    write(SEAL,dict(proofs=proofs,source=source(),lock=sha(data.LOCK),test=sha(CHECK)))
    print(len(proofs),flush=True)


def get(tag):
    f,r=files(tag)
    if tag==data.PILOT_TAG:
        assert sha(f)==read(CHECK)["pilot"]
    else:
        assert read(SEAL)["proofs"][tag]==sha(r)and read(r)["data"]==sha(f)
    return load(f)


def graph():
    prerequisites=[*REQUIRED,data.LOCK,CHECK]
    for k in data.GROUPS:
        yield job(k,["repeat_decide39.py","forecast",k],[f for tag in data.SETS[k]for f in files(tag)],
               pool="gpu",inputs=prerequisites,sources=STATIC)
    yield job("lock",["repeat_decide39.py","seal"],[SEAL],deps=data.GROUPS,sources=STATIC,inputs=prerequisites)


if __name__=="__main__":
    arg=sys.argv[1]
    if arg=="fixture":
        fixture()
    elif arg=="forecast":
        circle(sys.argv[2])
    elif arg=="queue":
        assert read(CHECK)["signature"]==source()
        run("repeatpredict",graph(),dict(gpu=5,cpu=1),reserve=19500,check="--check"in sys.argv)
    else:
        assert arg=="seal"
        lock()
