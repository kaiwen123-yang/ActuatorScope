"""Precommit all action decisions on visible features alone, then sign the stage-specific table."""
from base39 import *
import admission39 as learn
from admission39 import pr,d,truth,CTRL,R,TYPES,POLICIES,LEVELS,SEEDS,LOCK,CUT,MATRIX,PILOT
from jobs39 import job,run

SELECT=CTRL/"check/selected.json"
REVIEW=CTRL/"check/review.json"
SIGNED=CTRL/"plan"
ROLES=("tune","review","exam")
STATIC=[Path(a.__file__)for a in (learn,pr,truth,d)]


def source():
    return {**learn.source(),**signed(__file__)}


def inputs(stage):
    assert stage in ROLES
    q=[LOCK,pr.seal(stage)]
    if stage!="tune":
        q.append(SELECT)
    if stage=="exam":
        q.append(REVIEW)
    return q


def paths(k):
    return SIGNED/(k+".npz"),SIGNED/(k+".json")


def gate(x,threshold):
    assert x.ndim==6 and x.shape[0]==20 and x.shape[1]==1 and x.shape[-2:]==(15,4)
    # x is (method,1,cut,arm,candidate,outcome), thresholds are (method,levels).
    value=x[...,1].copy()
    value[-1]=x[-1,...,0]
    mask=(x[...,2].astype("d")<=threshold[:,:,None,None,None])&(value>.01)
    worth=np.where(mask,value,0.)
    selected=worth.argmax(-1)+2
    choice=np.where(worth.max(-1)>0.,selected,0)
    return choice.astype(np.int16)


def all_rules(k):
    assert d.ROLE[k]in ROLES
    features=d.features(k)
    rows=[]
    for m in TYPES:
        f=pr.read_one(k,learn.model(m))
        x=learn.observed(features,f,m)
        weights=[learn.unpack(m,s)for s in SEEDS]
        scores=learn.query(weights,x)
        rows.append(scores[...,:4].astype("f"))
    rows.append(rows[0])
    return np.stack(rows)


def limits(stage):
    if stage=="tune":
        return np.broadcast_to(np.array(LEVELS),(20,len(LEVELS)))
    if stage=="exam":
        assert read(REVIEW)["previous"]==sha(SELECT)
    entries=read(SELECT)["methods"]
    out=np.array([entries[m]["threshold"]for m in POLICIES])
    assert all(q in LEVELS for q in out)
    return out[:,None]


def decide(k):
    learn.setup()
    stage=d.ROLE[k]
    scores=all_rules(k)
    thresholds=limits(stage)
    actions=gate(scores[:,None],thresholds)
    assert actions.shape==(20,12 if stage=="tune"else 1,3,1024)
    assert not (actions==1).any()
    raw=d.get(k)
    for i,(arm,end) in enumerate(d.CUTS):
        packet=raw["packet"][:,arm,:end]
        cmd=raw["cmd"][:,arm,:end]
        identical=(packet[::2]==packet[1::2]).all((1,2))&(cmd[::2]==cmd[1::2]).all(1)
        for z in [scores[:,i],actions[:,:,i].reshape(-1,1024)]:
            np.testing.assert_array_equal(z[:,::2][:,identical],z[:,1::2][:,identical])
    f,r=paths(k)
    save(f,actions=actions,scores=scores[:-1],threshold=thresholds)
    write(r,dict(source=source(),stage=stage,tag=k,data=sha(f),inputs=[sha(q) for q in inputs(stage)]))
    print(k,actions.shape,(actions[:,:,CUT]>0).mean(),flush=True)


def freeze(stage):
    entries={}
    for k in MATRIX[stage]:
        f,r=paths(k)
        assert read(r)==dict(source=source(),stage=stage,tag=k,data=sha(f),inputs=[sha(q)for q in inputs(stage)])
        entries[k]=sha(r)
    write(truth.permit(stage),dict(source=source(),stage=stage,signed=entries,predictions=sha(pr.seal(stage)),
            models=sha(LOCK),inputs=[sha(q)for q in inputs(stage)]))
    print(stage,len(entries),flush=True)


def choices(k):
    stage=d.ROLE[k]
    meta=read(truth.permit(stage))
    f,r=paths(k)
    assert meta["stage"]==stage and meta["source"]==source()and meta["signed"][k]==sha(r)
    assert meta["inputs"]==[sha(q)for q in inputs(stage)]
    assert read(r)["data"]==sha(f)
    item=load(f)
    x=item["scores"]
    thresholds=limits(stage)
    expect=gate(np.concatenate((x,x[:1]),0)[:,None],thresholds)
    np.testing.assert_array_equal(item["actions"],expect)
    np.testing.assert_array_equal(item["threshold"],thresholds)
    return item


def graph(stage,dry=False):
    deps=MATRIX[stage]
    for k in deps:
        yield job(k,["admission_policy39.py","act",k],paths(k),pool="gpu",sources=STATIC,
               inputs=[]if dry else inputs(stage))
    yield job("freeze",["admission_policy39.py","freeze",stage],[truth.permit(stage)],deps=deps,
             sources=STATIC,inputs=[]if dry else inputs(stage))


def test():
    for stage in ROLES:
        g=dict(graph(stage,True))
        assert len(g)==len(MATRIX[stage])+1
        print(stage,len(g),flush=True)
    rng=np.random.default_rng(392945)
    example=rng.normal(size=(20,1,3,6,15,4)).astype("f")
    example[...,2]=rng.uniform(0,1,example[...,2].shape)
    example[0,0,0,0,:2,1]=2.
    example[0,0,0,0,:2,2]=0.
    example[0,0,0,0,2:,1]=0.
    example[1,0,0,0,:,1]=.01
    levels=limits("tune")
    index=gate(example,levels)
    assert (index[0,:,0,0]==2).all()and (index[1,:,0,0]==0).all()
    for i,m in enumerate(POLICIES):
        for j,h in enumerate(LEVELS):
            for phase in range(3):
                for arm in range(6):
                    bins=[(0.,0)]
                    for b,val in enumerate(example[i,0,phase,arm]):
                        value=float(val[0 if m=="raw_gain"else 1])
                        if float(val[2])<=h and value>.01:
                            bins.append((value,-b-2))
                    assert -max(bins)[1]==index[i,j,phase,arm]
    print("selection fixtures",index.size,flush=True)


if __name__=="__main__":
    cmd=sys.argv[1]
    if cmd=="test":
        test()
    elif cmd=="act":
        decide(sys.argv[2])
    elif cmd=="freeze":
        freeze(sys.argv[2])
    else:
        assert cmd=="queue"
        stage=sys.argv[2]
        run("admissionact"+stage,graph(stage),dict(cpu=1,gpu=4),reserve=17000,check="--check"in sys.argv)
