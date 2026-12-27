"""Single predeclared independent repetition of K4. No refitting and no prior curve selection."""
from base39 import *
import arrival_data39 as d
import admission_policy39 as policy
from arrival_data39 import early,past,original,u,fit37,anchor,simulate,CUTS
from jobs39 import job,run

ROOT=OUT/"repeat"
for f in ("input","features","decisions","scores","report"):
    (ROOT/f).mkdir(exist_ok=True,parents=True)
R=ROOT/"report"
PILOT="fresh_pilot"
GROUPS=tuple("fresh%02d"%j for j in range(32))
SEEDS0={PILOT:3922099,**{name:3922100+j for j,name in enumerate(GROUPS)}}
GROUP={name:j%8 for j,name in enumerate(GROUPS)}
KINDS={PILOT:"jitter",**{name:u.KINDS[j%4]for j,name in enumerate(GROUPS)}}
LEVELS=d.LEVELS
SPLIT=ROOT/"input/roots.json"
LOCK=ROOT/"features/sealed.json"
SOURCE=[Path(q.__file__)for q in (d,early,past,original,anchor,policy)]
for k,seed in SEEDS0.items():
    # Register additional identifiers only; the earlier membership lists stay unchanged.
    assert k not in d.SPEC and k not in d.SETS
    d.SPEC[k]=seed,64 if k==PILOT else 512,160,"repeat"
    d.K[k]=KINDS[k]
    d.SETS[k]=tuple(k+"_"+s for s in (("onset",)if k==PILOT else LEVELS))
    d.CASE.update({tag:tag.rsplit("_",1)[1]for tag in d.SETS[k]})
SETS={k:d.SETS[k]for k in SEEDS0}
PILOT_TAG=SETS[PILOT][0]
TAGS=tuple(q for k in GROUPS for q in SETS[k])
KEY={tag:k for k in SETS for tag in SETS[k]}


def source():
    return {**d.source(),**signed(__file__,*SOURCE)}


def paths(tag):
    return tuple(ROOT/"input"/(tag+s)for s in (".visible.npz",".label.npz",".json"))


def profiles(tag):
    return ROOT/"features"/(tag+".npz"),ROOT/"features"/(tag+".json")


def generate(k):
    kind=KINDS[k]
    shared=None
    for tag,p,cmd,goal,noise,amp in d.recipe(k):
        x,y,_,_=simulate(kind,p,cmd[:,0,:160])
        packets=[]
        for j in (0,1):
            z,trajectory,_,states=simulate(kind,p,cmd[:,j,160:],x,cmd[:,j,159],160)
            np.testing.assert_array_equal(z,states[:,-1])
            raw=np.concatenate((y,trajectory),1)
            packet=u.basic.ref.receive(raw,noise[:,:168])
            np.testing.assert_array_equal(packet[::2,:148],packet[1::2,:148])
            np.testing.assert_array_equal(raw[::2][amp==0],raw[1::2][amp==0])
            packets.append(packet)
        packet=np.stack(packets,axis=1)
        np.testing.assert_array_equal(packet[:,0,:161],packet[:,1,:161])
        history=[cmd,packet[:,:,:148],goal,noise,amp,p[:,np.setdiff1d(np.arange(32),[16,22,31])]]
        if shared is None:
            shared=history
        else:
            for lhs,rhs in zip(shared,history,strict=True):
                np.testing.assert_array_equal(lhs,rhs)
        a,b,r=paths(tag)
        save(a,cmd=cmd,packet=packet,ref=goal)
        # Only the reverse suffix is scored. Do not retain the raw forward trajectories.
        save(b,params=p,extra=amp,state=z,past=raw[...,:6],noise=noise[:,168:])
        write(r,dict(root=k,case=d.CASE[tag],kind=kind,seed=SEEDS0[k],initial=digest(cmd[:,:1,:48]),
            source=source(),input=sha(a),teacher=sha(b),assigned=digest(u.assign(k)),n=len(amp),
            nonzero=int((amp>0.).sum()),law=digest(p[:,31]),onset=digest(p[:,16]),delay=digest(p[:,22])))
        print(tag,kind,len(amp),flush=True)


def get(tag,hidden=False):
    a,b,r=paths(tag)
    q=read(r)
    assert q["source"]==source()and q["root"]==KEY[tag]and q["seed"]==SEEDS0[KEY[tag]]
    f=b if hidden else a
    assert sha(f)==q["teacher"if hidden else "input"]
    return load(f)


def encode(k):
    anchor.setup()
    assignments=u.assign(k)
    np.testing.assert_array_equal(assignments[::2],assignments[1::2])
    models={s:anchor.base.fetch("joint",s)for s in SEEDS}
    for tag in SETS[k]:
        view=get(tag)
        q=fit37.calibration(view["cmd"][::2,0,:48],view["packet"][::2,0,:48])
        fit={"fit_"+name:np.repeat(a,2,0)for name,a in q.items() if name in ("param","score","normalized","residual")}
        used={}
        for s,m in models.items():
            h=anchor.compute(m,fit,view)
            for key,a in h.items():
                if key not in used:
                    used[key]=np.empty_like(a)
                mask=assignments==s
                used[key][:,mask]=a[:,mask]
        a,r=profiles(tag)
        save(a,**used)
        write(r,dict(source=source(),base=[anchor.signature(s)for s in SEEDS],assigned=digest(assignments),
               prior=sha(paths(tag)[0]),data=sha(a)))
        print(tag,len(assignments),flush=True)


def features(tag):
    a,r=profiles(tag)
    if tag!=PILOT_TAG:
        assert read(LOCK)["features"][tag]==sha(r)
    assert read(r)==dict(source=source(),base=[anchor.signature(s)for s in SEEDS],
          assigned=digest(u.assign(KEY[tag])),prior=sha(paths(tag)[0]),data=sha(a))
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
    for k in (*past.ALL,*early.ALL):
        a=past.get(k)if k in past.ALL else early.get(k)
        insert(a["cmd"][0,::2],a["packet"][0,::2])
    for k in d.ROOTS:
        a=d.get(d.SETS[k][0])
        insert(a["cmd"][::2,0],a["packet"][::2,0])
    assert len(seen)==read(d.SPLIT)["current"]==284320
    registration=len(seen)
    signature={}
    for k in SETS:
        a=get(SETS[k][0])
        insert(a["cmd"][::2,0],a["packet"][::2,0])
        cells=[read(paths(tag)[-1])for tag in SETS[k]]
        if k!=PILOT:
            assert all(v["n"]==512 and v["nonzero"]==448 for v in cells)
            for field,indices in (("initial",range(6)),("assigned",range(6)),("law",(1,3)),
               ("law",(0,2,4,5)),("onset",(2,3)),("onset",(0,1,4,5)),("delay",range(4))):
                assert len({cells[i][field]for i in indices})==1
        signature[k]=dict(seed=SEEDS0[k],program=KINDS[k],group=GROUP.get(k,-1),n=cells[0]["n"],
               receipts=[sha(paths(tag)[-1])for tag in SETS[k]])
    assert len(seen)==300768
    write(SPLIT,dict(source=source(),roots=signature,prior=registration,current=len(seen)))
    print(registration,len(seen),flush=True)


def close():
    proof={}
    for tag in (PILOT_TAG,*TAGS):
        a,r=profiles(tag)
        assert sha(a)==read(r)["data"]and read(r)["source"]==source()
        proof[tag]=sha(r)
    write(LOCK,dict(features=proof,source=source(),split=sha(SPLIT)))
    print(len(proof),flush=True)


def graph():
    previous=OUT/"arrival/control/check/final.json"
    for k in SETS:
        yield job(k,["repeat_data39.py","generate",k],[p for tag in SETS[k]for p in paths(tag)],
                  deps=()if k==PILOT else (PILOT,),sources=SOURCE,inputs=[previous])
    for k in SETS:
        yield job("encode_"+k,["repeat_data39.py","encode",k],[p for tag in SETS[k]for p in profiles(tag)],
                  deps=[k],pool="gpu",sources=SOURCE,inputs=[anchor.base.files("joint",s)[-1]for s in SEEDS])
    yield job("census",["repeat_data39.py","census"],[SPLIT],deps=list(SETS),sources=SOURCE,inputs=[d.SPLIT])
    yield job("lock",["repeat_data39.py","seal"],[LOCK],deps=["census"]+["encode_"+k for k in SETS],
              sources=SOURCE,inputs=[previous])


if __name__=="__main__":
    cmd=sys.argv[1]
    if cmd=="queue":
        run("repeatdata",graph(),dict(cpu=6,gpu=3),reserve=22300,check="--check"in sys.argv)
    elif cmd=="pilot":
        generate(PILOT)
        encode(PILOT)
        x=features(PILOT_TAG)
        assert len(x["goal"][0])==128
        print("layout",len(dict(graph())),len(TAGS),flush=True)
    elif cmd in ("generate","encode"):
        (generate if cmd=="generate"else encode)(sys.argv[2])
    else:
        {"census":census,"seal":close}[cmd]()
