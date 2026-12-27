"""Descriptive reassignment at locked counts. Never deploy this batch-dependent diagnostic."""
from base39 import *
import early_score39 as study
import early_run39 as prev
import early_gate39 as gate
from early_run39 import TEST,SCHEDULE
from early_data39 import KINDS,SPEC
from jobs39 import run,job
from scipy.optimize import linear_sum_assignment

ROOT=OUT/"quota"
ROOT.mkdir(exist_ok=True)
LOCK=ROOT/"quota_choices.json"
CARD=OUT/"state/earlyloop.report.json"
MODE=("stress","local")
MEASURES=("qualified_mrad","gain_mrad","arm_bad","bad","harm","changed")


def signature():
    return {**study.signature(),**signed(__file__)}


def score(tag,mode,x):
    v=gate.array(x)
    a=gate.matrix(v,mode)
    pred=[gate.predict(a,mode,s)for s in SEEDS]
    g,p=(np.mean(c,axis=0)for c in zip(*pred,strict=True))
    m=v["picks"]!=0
    q=np.where(m&(g>.01),g/(.03+p),0.)
    k,n=x["same"].shape
    z=np.column_stack([np.zeros(len(a)),q]).reshape(k,n,4)
    ref=gate.get(tag)["scores"][MODE.index(mode)]
    np.testing.assert_array_equal(z.max(-1),ref)
    return z


def optimal(z,base):
    # Exact assignment. Columns are repeated according to the fixed quota.
    a=np.nonzero(np.bincount(base,minlength=4))[0]
    if len(a)==1:
        return base.copy()
    if len(a)==2:
        i,j=a
        row=np.full(len(base),j)
        which=np.argsort(z[:,j]-z[:,i],kind="stable")[:(base==i).sum()]
        row[which]=i
        return row
    col=np.sort(base)
    rows,idx=linear_sum_assignment(z[:,col],maximize=True)
    np.testing.assert_array_equal(rows,np.arange(len(base)))
    return col[idx]


def cohort(same,available):
    # This uses the actual multiplicity of identical received histories only
    # for matching. It is a cohort comparison, not an online controller.
    assert len(same)%2==0
    np.testing.assert_array_equal(same[::2],same[1::2])
    pattern=available.astype(int)@np.array([1,2,4])
    occupancy=np.zeros(len(same))
    for p in range(8):
        for paired in (False,True):
            keep=(pattern==p)&(same==paired)
            if not keep.any():
                continue
            rows=np.flatnonzero(keep)
            if paired:
                np.testing.assert_array_equal(rows[1::2],rows[::2]+1)
                assert not any(rows[::2]%2)
            bucket=rows.reshape(-1,1+int(paired))
            occupancy[bucket]+=1
            yield bucket
    np.testing.assert_array_equal(occupancy,1.)


def match(same,available,base,z):
    n=len(same)
    chosen=np.full(n,-1)
    coins=np.empty((n,4))
    check=0.
    blocks=0
    for bucket in cohort(same,available):
        i=bucket[:,0]
        if bucket.shape[1]>1:
            np.testing.assert_array_equal(z[i],z[i+1])
            np.testing.assert_array_equal(base[i],base[i+1])
        q=base[i]
        u=z[i]
        y=optimal(u,q)
        np.testing.assert_array_equal(np.sort(q),np.sort(y))
        h=np.arange(len(y))
        delta=(u[h,y]-u[h,q]).sum()
        assert delta>=-1.e-7
        check+=float(delta)*bucket.shape[1]
        chosen[bucket]=y[:,None]
        coins[bucket]=np.bincount(q,minlength=4)/len(q)
        blocks+=1
    assert (chosen>=0).all()
    legal=np.column_stack([np.ones(len(same),bool),available])
    assert legal[np.arange(len(same)),chosen].all()and (coins[~legal]==0.).all()
    np.testing.assert_array_equal(np.sort(chosen),np.sort(base))
    np.testing.assert_allclose(coins.sum(0),np.bincount(base,minlength=4))
    return chosen,coins,check,blocks


def paths(tag):
    return ROOT/(tag+".npz"),ROOT/(tag+".json")


def allocate(tag):
    gate.fixed()
    x=gate.features.get(tag)
    policies=prev.selected(tag,"frozen")[:2]
    available=x["picks"]!=0
    estimates=[score(tag,m,x)for m in MODE]
    v=np.empty((2,2,*policies.shape[1:]),dtype=np.int32)
    rand=np.zeros((*policies.shape,4))
    original=[]
    nblock=[]
    for a in range(2):
        for b in range(2):
            for j in range(4):
                r,c,delta,n=match(x["same"][j],available[j],policies[a,j],estimates[b][j])
                if a==b:
                    assert delta<1.e-6
                    original.append(float(delta))
                    # Keep the actual tie break for the original policy.
                    r=policies[a,j]
                v[a,b,j]=r
                rand[a,j]=c
                nblock.append(n)
    f,t=paths(tag)
    save(f,decision=v,random=rand)
    write(t,dict(source=signature(),prior=sha(CARD),tag=tag,record=sha(f),max_loss=max(original),
                 blocks=sum(nblock)//4,ref=sha(gate.predictions(tag)[1])))
    print(tag,sum(nblock)//4,flush=True)


def load_choice(tag):
    f,r=paths(tag)
    x=read(r)
    assert x["prior"]==sha(CARD)and x["ref"]==sha(gate.predictions(tag)[1])
    assert x["source"]==signature() and x["record"]==sha(f)
    return load(f)


def seal():
    for k in TEST:
        load_choice(k)
    write(LOCK,dict(source=signature(),inputs=sha(CARD),choices={k:sha(paths(k)[1])for k in TEST}))


def runscore():
    reg=read(LOCK)
    rows=[]
    gaps=[]
    counts=[]
    for tag in TEST:
        assert reg["choices"][tag]==sha(paths(tag)[1])
        x=load_choice(tag)
        data=prev.get(tag)
        true=data["change"]
        bad=(true[...,1:]>prev.sim.EPS).any(-1)
        y=np.stack([np.where(bad,0.,true[...,0]),true[...,0],bad.astype("d")],-1)
        masses={}
        for i,base in enumerate(MODE):
            coins=x["random"][i]
            random=(coins[...,None]*np.moveaxis(y,0,2)).sum(2).mean(1)
            for k,m in enumerate(MODE):
                chosen=x["decision"][i,k]
                observed=study.route(data,chosen)
                stats=study.validation.quantity(observed)
                values=np.stack([stats[q].mean(1)for q in MEASURES],-1)
                masses[i,k]=values
                for j,program in enumerate(KINDS):
                    where=chosen[j]
                    assert len(where)==2048
                    summary=dict(tag=tag,program=program,family=SPEC[tag][3],quota=base,score=m,parents=1024,
                        changed_from_quota=(where!=x["decision"][i,i,j]).mean())
                    rows.append(dict(**summary,**dict(zip(MEASURES,values[j],strict=True)),
                          **dict(zip(("random_qualified","random_gain","random_arm_bad"),random[j],strict=True))))
                    counts.append(dict(**summary,**dict(zip(SCHEDULE,np.bincount(where,minlength=4),strict=True))))
        full=masses[0,0]-masses[1,1]
        score0=masses[0,0]-masses[0,1]
        score1=masses[1,0]-masses[1,1]
        quality=.5*(score0+score1)
        amount=.5*(masses[0,0]-masses[1,0]+masses[0,1]-masses[1,1])
        np.testing.assert_allclose(quality+amount,full,atol=1.e-12)
        for j,case in enumerate(KINDS):
            for term,q in (("full",full),("stress_quota",score0),("local_quota",score1),
                           ("ranking",quality),("quota",amount)):
                gaps.append(dict(tag=tag,program=case,family=SPEC[tag][3],term=term,
                                 **dict(zip(MEASURES,q[j],strict=True))))
    summary=[]
    for term in ("full","stress_quota","local_quota","ranking","quota"):
        for k in MEASURES:
            a=np.array([v[k]for v in gaps if v["term"]==term]).reshape(8,4)
            avg=a.mean(1)
            summary.append(dict(term=term,measure=k,parents=8192,cells=32,mean=a.mean(),
                                min_group=avg.min(),max_group=avg.max(),positive_groups=int((avg>0).sum()),
                                positive_cells=int((a>0).sum()),**dict(zip(KINDS,a.mean(0),strict=True))))
    regression=[]
    for m in MODE:
        ref=next(x for x in table(prev.D/"tables/early_summary.csv")if x["method"]==m and x["program"]=="all")
        for key in MEASURES:
            v=np.mean([q[key]for q in rows if q["quota"]==m and q["score"]==m])
            regression.append(abs(v-float(ref[key])))
    assert max(regression)<1.e-10
    for k,v in (("cells",rows),("routes",counts),("splits",gaps),("summary",summary)):
        export(ROOT/f"quota_{k}.csv",v)
    write(ROOT/"quota_checked.json",dict(source=signature(),lock=sha(LOCK),original=max(regression),
         blocks=sum(read(paths(k)[1])["blocks"]for k in TEST),parents=8192))
    print(max(regression),len(rows),flush=True)


def probe():
    import itertools
    rng=np.random.default_rng(3917)
    for n in range(2,8):
        for j in range(8):
            z=rng.normal(size=(n,4))
            q=rng.integers(0,1+j%4,n)
            choice=optimal(z,q)
            brute=max(z[np.arange(n),p].sum() for p in itertools.permutations(q))
            np.testing.assert_allclose(z[np.arange(n),choice].sum(),brute)
    print("48 quota assignments matched complete enumeration",flush=True)


def graph():
    files=[Path(study.__file__),Path(prev.__file__),Path(gate.__file__)]
    for k in TEST:
        yield job(k,["route_quota39.py",k],paths(k),sources=files,
                  inputs=[CARD,prev.SELECTION,gate.predictions(k)[1],gate.GATE])
    yield job("lock",["route_quota39.py","lock"],[LOCK],deps=TEST,sources=files)
    yield job("score",["route_quota39.py","report"],[ROOT/("quota_"+k+".csv")for k in
              ("cells","routes","splits","summary")]+[ROOT/"quota_checked.json"],deps=["lock"],
              sources=files,inputs=[prev.FINAL,prev.D/"tables/early_summary.csv"])


if __name__=="__main__":
    cmd=sys.argv[1]
    if cmd=="test":
        probe()
    elif cmd=="lock":
        seal()
    elif cmd=="report":
        runscore()
    elif cmd=="queue":
        run("quota",graph(),dict(cpu=4,gpu=1),check="--check"in sys.argv)
    else:
        allocate(cmd)
