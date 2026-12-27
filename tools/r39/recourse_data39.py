"""First information set for experiments using real and hypothetical eight-step prefixes."""
from base39 import *
from jobs39 import job,run
import branch_data39 as plant
import dual_data39 as old
from branch_data39 import u,K,SPEC,TIER,fit37
import scale_input39 as census
import scale_data39 as units
import alias_features39 as anchor
import torch as t

Y=OUT/"recourse"
for directory in ("input","fit","first","post","prefix","reply","outcome","report","scores","validation"):
    (Y/directory).mkdir(exist_ok=True,parents=True)
TRAIN=old.TEST
TEST=tuple("retest%02d"%j for j in range(24))
PILOT="rehearsal"
TASK=old.TASK
TASKS={**old.TASKS,PILOT:"hold"}
K[PILOT]="jitter"
TIER[PILOT]="mixed"
SPEC[PILOT]=(3915099,64,160,"recourse")
for j,tag in enumerate(TEST):
    K[tag]=u.KINDS[j%4]
    TASKS[tag]=TASK[(j%12)//4]
    TIER[tag]="original"if j<12 else "mixed"
    SPEC[tag]=(3915100+j,256,160,"recourse")
ALL=(PILOT,*TRAIN,*TEST)
SPLIT=Y/"input/split.json"
READY=Y/"input/visible.json"
FIRST=Y/"first/locked.json"
LATER=Y/"reply/locked.json"


def source():
    return {**plant.source(),**signed(__file__,old.__file__,anchor.__file__)}


def files(tag):
    if tag in TRAIN:
        return old.paths(tag)
    assert tag in TEST or tag==PILOT
    return [Y/"input"/(tag+s)for s in (".seen.npz",".physical.npz",".json")]


def calibration(tag):
    if tag in TRAIN:
        return old.cpaths(tag)
    return [Y/"input"/(tag+s)for s in (".cal.npz",".cal.json")]


def representations(tag,step):
    assert step in ("input","post")
    f=Y/step/(tag+"_features.npz")
    return f,f.with_suffix(".json")


def generate(tag):
    assert tag in TEST or tag==PILOT
    p,cmd,r,noise,amp=plant.sample(tag)
    motion=cmd[:,0,:160]
    n=len(motion)
    x,w,g,_=plant.simulate(K[tag],p,motion)
    signal=u.basic.ref.receive(w,noise[:,:160])
    t0=.018+dict(advance=.010,hold=0.,reverse=-.014)[TASKS[tag]]*np.arange(8)
    tail=r.astype("d")
    tail[:,:6]=t0[-1]+(tail[:,5:6]-t0[-1])*np.arange(1,7)/6.
    goal=np.column_stack([np.broadcast_to(t0,(n,8)),tail])
    plan=t0+old.AMP[:,None]*old.SHAPE
    actions=np.broadcast_to(plan,(n,7,8))
    assert abs(plan).max()<=.15 and abs(np.diff(plan,axis=1)).max()<=.047
    assert (abs(actions[:,:,0]-motion[:,-1,None])<.047).all()
    assert np.array_equal(signal[::2,:148],signal[1::2,:148])
    assert np.array_equal(signal[::2][amp==0.],signal[1::2][amp==0.])
    a,b,q=files(tag)
    save(a,cmd=motion,packet=signal,ref=goal,plan=actions)
    save(b,z=p,state=x,extra=amp,past=w[:,:,:6],noise=noise[:,160:188])
    write(q,dict(source=source(),spec=SPEC[tag],driver=K[tag],task=TASKS[tag],tier=TIER[tag],
           visible=sha(a),hidden=sha(b),zero=int((amp==0.).sum())))
    print(tag,TIER[tag],TASKS[tag],K[tag],len(amp),flush=True)


def get(tag,hidden=False):
    if tag in TRAIN:
        z=old.get(tag,hidden)
        if hidden:
            z["z"]=np.column_stack([z["z"],np.tile([1.,0.],len(z["extra"]))])
        return z
    a,b,m=files(tag)
    info=read(m)
    assert info["source"]==source()and info["spec"]==list(SPEC[tag])
    f=b if hidden else a
    assert sha(f)==info["hidden"if hidden else "visible"]
    return load(f)


def fit(tag):
    if tag in TRAIN:
        return old.fit(tag)
    f,q=calibration(tag)
    assert read(q)==dict(source=source(),meta=sha(files(tag)[0]),parameters=sha(f))
    return load(f)


def subset(d,rows):
    return {k:v[rows]for k,v in d.items()}


@t.inference_mode()
def extract(tag,a,c,rx=None,pilot_seed=False):
    assert set(a)=={"cmd","packet","ref","plan"}
    assert set(c)=={"fit_param","fit_normalized","fit_residual","fit_score"}
    n=len(a["cmd"])
    seed=u.assign(tag) if not pilot_seed else np.full(n,6101)
    mult=1 if rx is None else 7
    if mult==1:
        cmd=a["cmd"]
        y=a["packet"]
    else:
        assert rx.shape==(n,7,8,3)
        cmd=np.column_stack([np.repeat(a["cmd"],7,0),a["plan"].reshape(-1,8)])
        y=np.concatenate([np.repeat(a["packet"],7,0),rx.reshape(-1,8,3)],1)
    c={k:np.repeat(x,mult,axis=0)for k,x in c.items()}
    goal=np.repeat(a["ref"][:,8:],mult,0)
    out={}
    for s in np.unique(seed):
        idx=np.flatnonzero(np.repeat(seed,mult)==s)
        key=np.column_stack([x[idx].reshape(len(idx),-1)for x in (cmd,y,goal,*c.values())])
        _,pick,undo=np.unique(key,axis=0,return_inverse=True,return_index=True)
        loc=idx[pick]
        f=anchor.base.fetch("joint",int(s))
        pieces=[]
        for j in range(0,len(loc),192):
            use=loc[j:j+192]
            piece=anchor.extract(f,subset(c,use),cmd[use],y[use],goal[use])
            pieces.append({k:w.cpu().numpy()for k,w in piece.items()})
        for name in pieces[0]:
            v=np.concatenate([w[name]for w in pieces])[undo.ravel()]
            if name not in out:
                out[name]=np.empty((n*mult,*v.shape[1:]),dtype=v.dtype)
            out[name][idx]=v
    for name,w in out.items():
        assert np.isfinite(w).all()
    if mult!=1:
        out={k:x.reshape(n,mult,*x.shape[1:])for k,x in out.items()}
    return out


def first(tag):
    anchor.setup()
    a=get(tag)
    if tag not in TRAIN:
        v=fit37.calibration(a["cmd"][::2,:48],a["packet"][::2,:48])
        theta={"fit_"+k:np.repeat(z,2,0)for k,z in v.items()if k in ("param","normalized","score","residual")}
        f,r=calibration(tag)
        save(f,**theta)
        write(r,dict(source=source(),meta=sha(files(tag)[0]),parameters=sha(f)))
    out=extract(tag,a,fit(tag))
    dest,r=representations(tag,"input")
    save(dest,**out)
    write(r,dict(source=source(),dataset=sha(files(tag)[-1]),fit=sha(calibration(tag)[-1]),
          models=[anchor.signature(s)["base"]for s in SEEDS],output=sha(dest)))
    print(tag,len(out["state"]),flush=True)


def visible(tag):
    f,r=representations(tag,"input")
    if tag!=PILOT:
        assert read(READY)["signatures"][tag]==sha(r)
    assert sha(f)==read(r)["output"] and read(r)["source"]==source()
    return load(f)


def split():
    seen,insert=census.census()
    for tag in units.ALL:
        a=units.get(tag)
        insert(a["cmd"],a["packet"][:,0])
    for tag in plant.ALL:
        a=plant.get(tag)
        insert(a["cmd"][::2,0],a["packet"][::2,0])
    assert len(seen)==232864
    ledger={}
    for tag in (PILOT,*TEST):
        a=get(tag)
        insert(a["cmd"][::2],a["packet"][::2])
        ledger[tag]=dict(inputs=sha(files(tag)[-1]),seed=SPEC[tag][0],count=SPEC[tag][1],
              program=K[tag],task=TASKS[tag],tier=TIER[tag])
    assert len(seen)==239072,len(seen)
    write(SPLIT,dict(prior=232864,new=6208,groups=ledger,training={k:sha(files(k)[-1])for k in TRAIN}))
    print(232864,len(seen),flush=True)


def freeze():
    report={}
    for tag in ALL:
        f,r=representations(tag,"input")
        assert read(r)["dataset"]==sha(files(tag)[-1])and read(r)["output"]==sha(f)
        report[tag]=sha(r)
    write(READY,dict(signatures=report,split=sha(SPLIT),source=source()))
    print(len(report),flush=True)


def graph():
    for tag in (PILOT,*TEST):
        yield job(tag,["recourse_data39.py","create",tag],files(tag),sources=[Path(plant.__file__)])
    for tag in ALL:
        paths=[*representations(tag,"input")]
        deps=[]
        if tag not in TRAIN:
            deps=[tag]
            paths+=calibration(tag)
        yield job("read_"+tag,["recourse_data39.py","first",tag],paths,deps=deps,pool="gpu",
                  sources=[Path(plant.__file__),Path(anchor.__file__)],
                  inputs=[anchor.base.files("joint",s)[2]for s in SEEDS])
    yield job("split",["recourse_data39.py","split"],[SPLIT],deps=(PILOT,*TEST))
    yield job("lock",["recourse_data39.py","lock"],[READY],deps=["split"]+["read_"+k for k in ALL])


if __name__=="__main__":
    stage=sys.argv[1]
    if stage=="queue":
        run("recourseinputs",graph(),dict(cpu=5,gpu=1),reserve=16500,check="--check"in sys.argv)
    elif stage=="split":
        split()
    elif stage=="lock":
        freeze()
    else:
        {"create":generate,"first":first}[stage](sys.argv[2])
