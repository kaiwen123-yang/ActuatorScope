"""New simulated parents and six paired interventions, sharing a strictly historical measurement clock."""
from base39 import *
import early_data39 as early
import branch_data39 as old
import alias_features39 as anchor
from early_data39 import past
from branch_data39 import u,SPEC,K,original,simulate,fit37,CUTS,PHASE
from arrival_step39 import ROOT
from jobs39 import job,run

LEVELS=("base","mix","onset","both","fast","slow")
PILOT="at_pilot"
FIT=tuple(f"at_fit{j:02d}"for j in range(16))
TUNE=tuple(f"at_tune{j}"for j in range(8))
REVIEW=tuple(f"at_review{j}"for j in range(8))
HELD=tuple(f"at_exam{j}"for j in range(8))
FAMILIES={"pilot":(PILOT,),"fit":FIT,"tune":TUNE,"review":REVIEW,"exam":HELD}
ROOTS=tuple(k for keys in FAMILIES.values()for k in keys)
SPLIT=ROOT/"input/split.json"
FEATURES=ROOT/"feature/sealed.json"
SPEC[PILOT]=(3920099,64,160,"arrival")
K[PILOT]="jitter"
CELLS={PILOT:("both",)}
for keys,seed in zip((FIT,TUNE,REVIEW,HELD),(3920100,3920200,3920300,3920400),strict=True):
    for j,k in enumerate(keys):
        SPEC[k]=(seed+j,512,160,"arrival")
        K[k]=u.KINDS[j%4 if keys==HELD else j%2]
        CELLS[k]=LEVELS if keys==HELD else (LEVELS[(j//2)%4],)
SETS={k:tuple(k+"_"+level for level in CELLS[k]) for k in ROOTS}
TAGS=tuple(k for names in SETS.values()for k in names)
KEY={t:k for k,v in SETS.items()for t in v}
CASE={t:t.rsplit("_",1)[1]for t in TAGS}
ROLE={t:name for name,keys in FAMILIES.items()for k in keys for t in SETS[k]}
STATIC=[Path(y.__file__)for y in (early,past,old,original,anchor)]
assert len(ROOTS)==41 and len(TAGS)==81


def source():
    return {**old.source(),**early.sources(),**signed(__file__,*STATIC)}


def files(tag):
    assert tag in TAGS
    return tuple(ROOT/"input"/(tag+s)for s in (".visible.npz",".object.npz",".json"))


def profiles(tag):
    return ROOT/"feature"/(tag+".npz"),ROOT/"feature"/(tag+".json")


def recipe(k):
    a,plans,ref,noise,amp=original.make(k)
    n=len(amp)
    rng=np.random.default_rng([392038,SPEC[k][0]])
    ratio=rng.uniform(.65,.95,n)
    onset=rng.integers(148,160,n)
    short=rng.integers(1,4,n)
    long=rng.integers(16,19,n)
    for tag in SETS[k]:
        case=CASE[tag]
        params=a.copy()
        rate=ratio if case in ("both","mix")else np.ones(n)
        if case in ("both","onset"):
            params[:,16]=np.repeat(onset,2)
        if case in ("fast","slow"):
            params[:,22]=np.repeat(short if case=="fast"else long,2)
        v=np.column_stack([params,np.stack([rate,1.-rate],1).reshape(-1)])
        np.testing.assert_array_equal(abs(v[:,23]),np.repeat(amp,2))
        np.testing.assert_array_equal(v[::2,:23],v[1::2,:23])
        assert (v[:,16]>=148).all()
        yield tag,v,*(np.repeat(q,2,0)for q in (plans,ref,noise)),amp


def generate(k):
    template=None
    original_params=None
    for tag,p,cmd,ref,noise,amp in recipe(k):
        role=CASE[tag]
        if template is None:
            original_params=p.copy()
        else:
            indices=np.setdiff1d(np.arange(32),[16,22,31])
            np.testing.assert_array_equal(p[:,indices],original_params[:,indices])
        x,y,_,_=simulate(K[k],p,cmd[:,0,:160])
        if role=="base":
            np.testing.assert_array_equal(y,original.simulate(K[k],p[:,:31],cmd[:,0,:160])[1])
        packets=[]
        states=[]
        logs=[]
        for j in range(2):
            nxt,trace,_,seq=simulate(K[k],p,cmd[:,j,160:],x,cmd[:,j,159],160)
            np.testing.assert_array_equal(nxt,seq[:,-1])
            raw=np.concatenate([y,trace],1)
            packet=u.basic.ref.receive(raw,noise[:,:168])
            np.testing.assert_array_equal(packet[::2,:148],packet[1::2,:148])
            np.testing.assert_array_equal(raw[::2][amp==0],raw[1::2][amp==0])
            packets.append(packet)
            states.append(np.stack((x,nxt),1))
            logs.append(raw[...,:6])
        packet=np.stack(packets,1)
        np.testing.assert_array_equal(packet[:,0,:161],packet[:,1,:161])
        cold=(packet[:,:,:148],cmd,ref,noise,amp)
        if template is None:
            template=cold
        else:
            for a,b in zip(cold,template,strict=True):
                np.testing.assert_array_equal(a,b)
        f,g,m=files(tag)
        save(f,cmd=cmd,packet=packet,ref=ref)
        save(g,params=p,extra=amp,noise=noise[:,168:],state=np.stack(states,1),past=np.stack(logs,1))
        write(m,dict(root=k,role=ROLE[tag],case=CASE[tag],spec=SPEC[k],source=source(),program=K[k],
                 observed=sha(f),object=sha(g),zero=int((amp==0).sum()),shares=digest(p[:,31]),
                 switch=digest(p[:,16]),delay=digest(p[:,22]),seed_assignment=digest(u.assign(k))))
        print(tag,K[k],len(amp),flush=True)


def get(tag,teacher=False):
    a,b,r=files(tag)
    v=read(r)
    assert v["source"]==source() and v["spec"]==list(SPEC[KEY[tag]]) and v["case"]==CASE[tag]
    f=b if teacher else a
    assert sha(f)==v["object" if teacher else "observed"]
    return load(f)


def encode(tag):
    anchor.setup()
    view=get(tag)
    assert set(view)=={"cmd","packet","ref"}
    fit=fit37.calibration(view["cmd"][::2,0,:48],view["packet"][::2,0,:48])
    cal={"fit_"+k:np.repeat(v,2,0)for k,v in fit.items()if k in ("param","score","normalized","residual")}
    ids=u.assign(KEY[tag])
    np.testing.assert_array_equal(ids[::2],ids[1::2])
    out={}
    for seed in SEEDS:
        f=anchor.compute(anchor.base.fetch("joint",seed),cal,view)
        use=ids==seed
        for k,v in f.items():
            if k not in out:
                out[k]=np.empty_like(v)
            out[k][:,use]=v[:,use]
    a,r=profiles(tag)
    save(a,**out)
    write(r,dict(source=source(),sig=[anchor.signature(s)for s in SEEDS],
            prior=sha(files(tag)[0]),result=sha(a),seed=digest(ids)))
    print(tag,len(ids),flush=True)


def features(tag):
    a,r=profiles(tag)
    if KEY[tag]!=PILOT:
        assert read(FEATURES)["records"][tag]==sha(r)
    assert read(r)==dict(source=source(),sig=[anchor.signature(s)for s in SEEDS],
        prior=sha(files(tag)[0]),result=sha(a),seed=digest(u.assign(KEY[tag])))
    return load(a)


def census():
    seen,insert=past.census.census()
    for k in past.units.ALL:
        a=past.units.get(k)
        insert(a["cmd"],a["packet"][:,0])
    for k in past.branch.ALL:
        a=past.branch.get(k)
        insert(a["cmd"][::2,0],a["packet"][::2,0])
    for k in (past.previous.PILOT,*past.previous.TEST):
        a=past.previous.get(k)
        insert(a["cmd"][::2],a["packet"][::2])
    for k in past.ALL:
        a=past.get(k)
        insert(a["cmd"][0,::2],a["packet"][0,::2])
    for k in early.ALL:
        a=early.get(k)
        insert(a["cmd"][0,::2],a["packet"][0,::2])
    previous=len(seen)
    assert previous==read(early.SPLIT)["total"]==263776
    rows=[]
    for k in ROOTS:
        seq=SETS[k]
        a=get(seq[0])
        insert(a["cmd"][::2,0],a["packet"][::2,0])
        records={CASE[t]:read(files(t)[-1])for t in seq}
        if k in HELD:
            for key,matches in (("shares",(("base","onset","fast","slow"),("both","mix"))),
                    ("switch",(("base","mix","fast","slow"),("onset","both"))),
                    ("delay",(("base","mix","onset","both"),)),("seed_assignment",(LEVELS,))):
                for group in matches:
                    assert len({records[q][key]for q in group})==1
        for tag in seq:
            x=records[CASE[tag]]
            rows.append(dict(tag=tag,seed=SPEC[k][0],program=K[k],role=ROLE[tag],case=CASE[tag],
                    parents=SPEC[k][1],zeros=x["zero"],header=sha(files(tag)[-1])))
    assert len(seen)==284320 and len(rows)==81
    export(ROOT/"input/arrival_roots.csv",rows)
    write(SPLIT,dict(previous=previous,current=len(seen),added=len(seen)-previous,
          roots=sha(ROOT/"input/arrival_roots.csv"),source=source(),
          groups={k:sha(files(k)[-1])for k in TAGS}))
    print(previous,len(seen),flush=True)


def lock():
    x=read(SPLIT)
    docs={}
    for t in TAGS:
        a,r=profiles(t)
        assert x["groups"][t]==sha(files(t)[-1])
        v=read(r)
        assert v["source"]==source()and v["result"]==sha(a)
        docs[t]=sha(r)
    write(FEATURES,dict(split=sha(SPLIT),records=docs,source=source()))
    print(len(docs),flush=True)


def graph():
    for k in ROOTS:
        yield job(k,["arrival_data39.py","generate",k],[f for tag in SETS[k] for f in files(tag)],
                  deps=()if k==PILOT else (PILOT,),sources=STATIC)
    for tag in TAGS:
        yield job("feature_"+tag,["arrival_data39.py","encode",tag],profiles(tag),pool="gpu",deps=[KEY[tag]],
                  inputs=[anchor.base.files("joint",seed)[-1]for seed in SEEDS],sources=STATIC)
    yield job("census",["arrival_data39.py","census"],[SPLIT,ROOT/"input/arrival_roots.csv"],
                deps=ROOTS,sources=STATIC,inputs=[early.SPLIT])
    yield job("lock",["arrival_data39.py","lock"],[FEATURES],deps=["census"]+["feature_"+k for k in TAGS],
              sources=STATIC)


if __name__=="__main__":
    cmd=sys.argv[1]
    if cmd in ("generate","encode"):
        (generate if cmd=="generate"else encode)(sys.argv[2])
    elif cmd=="queue":
        run("arrivaldata",graph(),dict(cpu=5,gpu=2),reserve=24000,check="--check"in sys.argv)
    else:
        {"census":census,"lock":lock}[cmd]()
