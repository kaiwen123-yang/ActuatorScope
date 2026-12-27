"""Three information sets for a delayed task cue. The cue is not a scalar in the initial interface."""
from base39 import *
import repeat_data39 as history
from repeat_data39 import d,early,past,u,fit37
from base37 import SIGMA
from jobs39 import run,job

ROOT=OUT/"preparation"
for sub in ("initial","forecast","prefix","cost","learn","plans","scores","report","pilot"):
    (ROOT/sub).mkdir(exist_ok=True,parents=True)
R=ROOT/"report"
PILOT="prep_pilot"
TRAIN=tuple(f"prep_fit{k}"for k in range(8))
CAL=tuple(f"prep_bin{k}"for k in range(4))
TEST=tuple(f"prep_exam{k}"for k in range(8))
TAGS=(PILOT,*TRAIN,*CAL,*TEST)
KINDS={PILOT:"jitter"}
SPEC=u.SPEC
SPEC[PILOT]=(3930099,64,160,"prepare")
for keys,base in ((TRAIN,3930100),(CAL,3930200),(TEST,3930300)):
    for j,k in enumerate(keys):
        SPEC[k]=(base+j,512,160,"prepare")
        KINDS[k]=u.KINDS[j%(4 if keys==TEST else 2)]
CONDITIONS=("early","late","none","shift")
AMPLITUDE=np.array([0.,.006,-.006,.015,-.015,.030,-.030])
WAVE=np.array([0.,.5,1.,.5,-.5,-1.,-.5,0.])
ACTIONS=np.outer(AMPLITUDE,WAVE)
assert (ACTIONS[:,0]==0.).all()and(ACTIONS[:,-1]==0.).all()and abs(np.diff(ACTIONS)).max()<=.047
SPLIT=ROOT/"initial/isolated.json"
LOCK=ROOT/"initial/ready.json"
BEFORE=ROOT/"plans/first.json"
AFTER=ROOT/"plans/second.json"
STATIC=[Path(q.__file__) for q in (u,history,d,early,fit37)]


def source():
    return {**history.source(),**signed(__file__,*STATIC),
       "commands":digest(ACTIONS),"programs":{k:hashlib.sha256(u.code(k).encode()).hexdigest() for k in u.KINDS}}


def files(k):
    return tuple(ROOT/"initial"/(k+q)for q in (".seen.npz",".hidden.npz",".json"))


def calibration(k):
    return ROOT/"initial"/(k+".fit.npz"),ROOT/"initial"/(k+".fit.json")


def make(k):
    seed,n,length,_=SPEC[k]
    rng=np.random.default_rng([393013,seed])
    base,cmd=u.basic.draw.devices(seed,n,length,rng.random(n)<.35,np.zeros(n,bool))
    cmd[:,135:140]=cmd[:,134,None]*(1.-np.arange(1,6)/5.)
    cmd[:,140:]=0.
    assert abs(np.diff(cmd[:,134:])).max()<=.047 and not cmd[:,-20:].any()
    p=np.column_stack((np.repeat(base,2,0),np.zeros(2*n)))
    p[:,16]=5000
    p[:,15]=p[:,0]
    z=u.devices(k,p,KINDS[k])
    np.testing.assert_array_equal(z[::2],z[1::2])
    x,y,_,_=u.simulate(KINDS[k],z[::2],cmd)
    noise=rng.normal(size=(n,188,3))*SIGMA
    packet=u.basic.ref.receive(y,noise[:,:160])
    low=rng.uniform(.0038,.008,n)
    heavy=rng.uniform(.015,.0195,n)
    inertia=np.column_stack((low,heavy)).reshape(-1)
    # The extra mismatch is shared by the two future load scenarios.
    mult=np.repeat(rng.uniform(.60,1.50,size=(n,2)),2,0)
    shift=np.repeat(rng.integers(2,7,n),2)
    setups=[]
    for effect in CONDITIONS:
        q=z.copy()
        if effect!="none":
            q[:,15]=inertia
            q[:,16]=168 if effect=="late" else 160
        if effect=="shift":
            q[:,18]=(q[:,4]*mult[:,0]).clip(.012,.29)
            q[:,21]=(q[:,5]/mult[:,0]).clip(.025,7.)
            q[:,19]=(q[:,1]*mult[:,1]).clip(28.,202.)
            q[:,20]=(q[:,2]/mult[:,1]).clip(.0003,.011)
            q[:,22]=(q[:,6]+np.where(q[:,6]<=9.,1.,-1.)*shift).clip(1.,18.)
        idx=np.setdiff1d(np.arange(31),[15])
        np.testing.assert_array_equal(q[::2,idx],q[1::2,idx])
        setups.append(q.reshape(n,2,31))
    # Both possible tasks and their common magnitude are known. There is no selected task at this cut.
    amplitude=rng.uniform(.045,.105,(n,1))
    tick=np.arange(1,21)
    motion=amplitude*(np.minimum(tick/6.,1.)-1.5*((tick-10.)/8.).clip(0.,1.))
    targets=np.stack((motion,-motion),1)
    assert (targets[:,0]==-targets[:,1]).all() and np.isfinite(targets).all()
    f,g,r=files(k)
    save(f,cmd=cmd,packet=packet,options=targets)
    save(g,z=np.stack(setups),x=x,past=y[...,:6],noise=noise[:,160:])
    write(r,dict(tag=k,seed=seed,parents=n,program=KINDS[k],outcomes=CONDITIONS,
            source=source(),visible=sha(f),objects=sha(g),assigned=digest(u.assign(k)[::2])))
    print(k,n,KINDS[k],flush=True)


def get(k,hidden=False):
    a,b,r=files(k)
    q=read(r)
    assert q["source"]==source()and q["tag"]==k
    f=b if hidden else a
    assert sha(f)==q["objects" if hidden else "visible"]
    return load(f)


def fit(k):
    fit37.motor.setup()
    v=get(k)
    prior=fit37.calibration(v["cmd"][:,:48],v["packet"][:,:48])
    fields={"fit_"+name:q for name,q in prior.items()if name in ("param","score","normalized","residual")}
    a,r=calibration(k)
    save(a,**fields)
    write(r,dict(source=source(),posterior=sha(a),prior=sha(files(k)[0])))
    print(k,len(v["cmd"]),flush=True)


def calibrated(k):
    a,r=calibration(k)
    assert read(r)==dict(source=source(),posterior=sha(a),prior=sha(files(k)[0]))
    if k!=PILOT:
        assert read(LOCK)["calibrations"][k]==sha(r)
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
    for k in history.SETS:
        a=history.get(history.SETS[k][0])
        insert(a["cmd"][::2,0],a["packet"][::2,0])
    before=len(seen)
    assert before==300768
    rows={}
    for tag in TAGS:
        q=get(tag)
        insert(q["cmd"],q["packet"])
        rows[tag]=dict(spec=SPEC[tag],program=KINDS[tag],receipt=sha(files(tag)[-1]))
    assert len(seen)==before+10304
    write(SPLIT,dict(source=source(),before=before,total=len(seen),groups=rows))
    print(before,len(seen),flush=True)


def ready():
    assert read(SPLIT)["source"]==source()
    header={}
    for k in TAGS:
        a,r=calibration(k)
        assert read(r)==dict(source=source(),posterior=sha(a),prior=sha(files(k)[0]))
        header[k]=sha(r)
    write(LOCK,dict(split=sha(SPLIT),source=source(),calibrations=header))


def graph():
    for k in TAGS:
        yield job(k,["prepare_data39.py","create",k],files(k),sources=STATIC,deps=()if k==PILOT else (PILOT,))
    for k in TAGS:
        yield job("prior_"+k,["prepare_data39.py","prior",k],calibration(k),pool="gpu",deps=[k],sources=STATIC)
    yield job("split",["prepare_data39.py","split"],[SPLIT],deps=TAGS,inputs=[history.SPLIT],sources=STATIC)
    yield job("ready",["prepare_data39.py","ready"],[LOCK],deps=["split"]+["prior_"+k for k in TAGS],sources=STATIC)


if __name__=="__main__":
    method=sys.argv[1]
    if method=="queue":
        run("preparedata",graph(),dict(cpu=3,gpu=2),reserve=21000,check="--check"in sys.argv)
    elif method=="test":
        make(PILOT)
        fit(PILOT)
        print(len(dict(graph())),flush=True)
    elif method in ("create","prior"):
        (make if method=="create"else fit)(sys.argv[2])
    else:
        {"split":census,"ready":ready}[method]()
