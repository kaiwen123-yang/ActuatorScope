"""Own-feedback C experiment, exact same query count, fixed arms, no calibration on test."""
from base39 import *
import torch as t
import ray_data39 as data
import rays39 as policy
import loop39 as ref
from ray_data39 import BASE,TAGS,SPEC,u,KINDS,profile
from loop39 import older,validate,decision_check,fc,subset,CLOCK,laws

CONFIGS=(("joint",policy.SEARCH,("native","strict15")),
         *((m,("mean_dir","ray"),("native","strict15"))for m in ("single","neural","direct","nodiff")),
         *((m,("mean_dir","ray"),("native",))for m in ("U_drive","M_average")))
JOBS=tuple((m,q,r)for m,searches,rules in CONFIGS for q in searches for r in rules)
assert len(JOBS)==len(set(JOBS))==28


def version():
    return {**ref.source(),**data.signature(),**signed(__file__,policy.__file__,SRC/"ray_check39.py")}


def outputs(m,q,r,tag):
    f=BASE/f"{m}_{q}_{r}_{tag}.npz"
    return [f,f.with_suffix(".json")]


@t.inference_mode()
def episode(net,m,q,r,kind,v,h,check=False):
    dev=policy.Controller(m,net,q)
    state=older.score.start(v,h)
    history=older.legal(v)
    plan=np.zeros((len(v["cmd"]),20),"f")
    result=[]
    real=[]
    for j,(tick,end)in enumerate(zip(CLOCK,(4,8,12,20),strict=True)):
        dev.observe(history,check=check)
        previous=plan[:,tick:].copy()
        rec=dev.decide(v["ref"][:,tick:20],previous,r,check=check)
        decision_check(rec,previous,r)
        plan[:,tick:]=rec["action"]
        ix=rec["choice"]
        ii=np.arange(len(ix)),ix
        x,ob,state=older.score.execute(kind,v,h,laws.CONTINUE,plan[:,tick:end],tick,state)
        history=older.advance(history,x,ob)
        real.append(x)
        result.append(dict(choice=ix.astype("i"),plans=plan.copy(),count=rec["allowed"].sum(1).astype("i")-1,
                effect=rec["forecast"][ii],risk=rec["probability"][ii]))
    return dict(trace=np.concatenate(real,1),**{k:np.stack([v[k]for v in result],1)for k in result[0]})


def run(m,q,r):
    fc.setup()
    assert (m,q,r)in JOBS
    assert read(BASE/"interface.json")["version"]==version()
    nets={s:fc.network(m,s)for s in SEEDS}
    sig=dict(dependencies=version(),training=sha(fc.net.MODELS/"locked.json"),
       inputs=sha(BASE/"split.json"),weights={str(s):fc.fingerprint(m,s)for s in SEEDS})
    for tag in TAGS:
        f,p=outputs(m,q,r,tag)
        if p.exists():
            assert read(p)==dict(tag=tag,model=m,policy=q,rule=r,sha=sha(f),meta=sig)
            continue
        v,h=data.get(tag),data.get(tag,True)
        grid=[]
        s=u.assign(tag)
        assert np.array_equal(s[::2],s[1::2])
        for i,kind in enumerate(KINDS):
            x,y=profile(v,i),profile(h,i)
            a={}
            for seed,net in nets.items():
                row=np.flatnonzero(s==seed)
                z=episode(net,m,q,r,kind,subset(x,row),subset(y,row))
                for key,piece in z.items():
                    if key not in a:
                        a[key]=np.empty((len(s),*piece.shape[1:]),piece.dtype)
                    a[key][row]=piece
            if SPEC[tag][3]=="future":
                delta=y["z"][1::2,16]-160
                same=np.arange(20)[None]<=delta[:,None]
                np.testing.assert_array_equal(a["trace"][::2,:,0][same],a["trace"][1::2,:,0][same])
                np.testing.assert_array_equal(a["plans"][::2,0],a["plans"][1::2,0])
            grid.append(validate(kind,x,y,a))
        save(f,**{k:np.stack([x[k]for x in grid])for k in grid[0]})
        write(p,dict(tag=tag,model=m,policy=q,rule=r,sha=sha(f),meta=sig))
        print(m,q,r,tag,flush=True)


def pilot():
    fc.setup()
    pilot=data.alias.sample.PILOT
    x,h=[subset(profile(data.alias.sample.data(pilot,gold),3),slice(0,8)) for gold in (False,True)]
    base=ref.replay.baseline("jitter",x,h)
    summary=[]
    for m,modes,rules in CONFIGS:
        net=fc.network(m,6101,True)
        for q in modes:
            for r in rules:
                a=episode(net,m,q,r,"jitter",x,h,True)
                out=validate("jitter",x,h,a,base)
                if q=="mean_dir":
                    b=ref.execute(m,net,r,None,"jitter",x,h)
                    for k in ("plans","trace","choice"):
                        np.testing.assert_array_equal(a[k],b[k])
                summary.append(dict(model=m,search=q,rule=r,arms=len(x["cmd"]),chosen=int((a["choice"]>0).sum())))
                print(m,q,r,flush=True)
    assert len(summary)==28
    write(BASE/"interface.json",dict(version=version(),pilot=summary,proof=sha(BASE/"proof.json")))


if __name__=="__main__":
    if sys.argv[1]=="pilot":
        pilot()
    else:
        run(*sys.argv[1:])
