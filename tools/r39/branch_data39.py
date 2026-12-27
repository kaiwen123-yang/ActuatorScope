"""New development parents. The plant, not the estimator, changes the onset and load mixture."""
from base39 import *
from functools import lru_cache
import ctypes as ct
import fcntl
import subprocess as sp
import alias_data39 as original
import alias_features39 as anchor
import scale_input39 as census
import scale_data39 as units
from alias_data39 import u,SPEC,K,PHASE,CUTS,SIGMA,fit37
from branch39 import ROOT
from jobs39 import job,run

PILOT="z_pilot"
TEST=tuple(f"z_{j}"for j in range(8))
ALL=(PILOT,*TEST)
TIER={PILOT:"mixed"}
SPEC[PILOT]=(3914099,64,160,"branch")
K[PILOT]="jitter"
for j,tag in enumerate(TEST):
    TIER[tag]="original"if j<4 else "mixed"
    SPEC[tag]=(3914100+j,512,160,"branch")
    K[tag]=u.KINDS[j%4]
SPLIT=ROOT/"input/split.json"
FEATURES=ROOT/"input/features.json"


def code(kind):
    text=original.source(kind)
    change=u.basic.replace_once
    text=change(text,"kp,kd,speed,back,gain,band;","kp,kd,speed,back,gain,band,fraction;")
    text=change(text,"param+i*31; Model m0=before(p),m1=after(m0,p);",
        "param+i*32; Model m0=before(p),m1=after(m0,p);m0.fraction=m1.fraction=p[31];")
    phi="r"if kind in u.KINDS[:2]else "(1.5*r-.5*r*r*r)"
    clip=".04"if kind in u.KINDS[:2]else ".08"
    a,b=text.index("double off=external;"),text.index("double slip=abs(x.w)")
    text=text[:a]+f"""
      double rload=clamp(x.w/{clip},-1.,1.);
      double off=abs(external)*(fraction+(1.-fraction)*{phi.replace('r','rload')});
      """+text[b:]
    return change(text,"void integrate_alias(","void integrate_mixture(")


@lru_cache(None)
def kernel(kind):
    s=code(kind)
    lib=ROOT/"kernel"/("mix_"+hashlib.sha256(s.encode()).hexdigest()[:24]+".so")
    with (ROOT/"kernel/mixture.lock").open("a")as file:
        fcntl.flock(file,fcntl.LOCK_EX)
        if not lib.is_file():
            temp=lib.with_suffix(".part")
            sp.run(["g++","-O3","-fPIC","-std=c++17","-fopenmp","-ffp-contract=off",
                   "-shared","-x","c++","-","-o",str(temp)],input=s,text=True,check=True)
            temp.replace(lib)
    k=ct.CDLL(str(lib)).integrate_mixture
    k.argtypes=[ct.c_int]*5+[ct.c_void_p]*8
    k.restype=None
    return k


def simulate(kind,parameters,cmd,x=None,previous=None,start=0,sub=4):
    n,h=cmd.shape
    if x is None:
        x,previous=np.zeros((n,10)),np.zeros(n)
    assert x.shape==(n,10)and parameters.shape==(n,32)and previous.shape==(n,)
    assert sub in (4,8)
    a=[np.ascontiguousarray(v,"d")for v in (parameters,x,previous,cmd)]
    y=[np.empty((n,10)),np.empty((n,h,10)),np.empty((n,h,6)),np.empty((n,h,10))]
    kernel(kind)(n,h,start,sub,1,*[v.ctypes.data for v in a+y])
    assert all(np.isfinite(v).all()for v in y)
    return y


def source():
    return {**original.version(),**signed(__file__,anchor.__file__,census.__file__),
          "mix_programs":{k:hashlib.sha256(code(k).encode()).hexdigest()for k in u.KINDS}}


def files(tag):
    return [ROOT/"input"/(tag+q) for q in (".seen.npz",".latent.npz",".json")]


def profiles(tag,s):
    f=ROOT/"input"/f"{tag}_{s}.npz"
    return f,f.with_suffix(".json")


def sample(tag):
    p,plans,goal,noise,amplitude=original.make(tag)
    n=len(amplitude)
    rate=np.ones(n)
    if TIER[tag]=="mixed":
        rng=np.random.default_rng([391410,SPEC[tag][0]])
        rate=rng.uniform(.65,.95,n)
        p[:,16]=np.repeat(rng.integers(148,160,n),2)
    shares=np.column_stack([rate,1.-rate]).reshape(-1)
    params=np.column_stack([p,shares])
    assert np.array_equal(abs(params[:,23]),np.repeat(amplitude,2))
    return params,np.repeat(plans,2,axis=0),np.repeat(goal,2,axis=0),np.repeat(noise,2,axis=0),amplitude


def generate(tag):
    parameters,cmd,ref,noise,amplitude=sample(tag)
    n=len(amplitude)
    kind=K[tag]
    x,y,grid,states=simulate(kind,parameters,cmd[:,0,:160])
    if TIER[tag]=="original":
        base=original.simulate(kind,parameters[:,:31],cmd[:,0,:160])
        for left,right in zip((x,y,grid,states),base,strict=True):
            np.testing.assert_array_equal(left,right)
    outcomes=[]
    observed=[]
    logs=[]
    for j in (0,1):
        nxt,tape,g,z=simulate(kind,parameters,cmd[:,j,160:],x,cmd[:,j,159],160)
        np.testing.assert_array_equal(nxt,z[:,-1])
        raw=np.concatenate((y,tape),axis=1)
        packet=u.basic.ref.receive(raw,noise[:,:168])
        np.testing.assert_array_equal(packet[::2,:148],packet[1::2,:148])
        np.testing.assert_array_equal(raw[::2][amplitude==0],raw[1::2][amplitude==0])
        if TIER[tag]=="original":
            comp=original.simulate(kind,parameters[:,:31],cmd[:,j])
            np.testing.assert_array_equal(comp[1],raw)
        observed.append(packet)
        outcomes.append(np.stack((x,nxt),1))
        logs.append(raw[...,:6])
    packet=np.stack(observed,1)
    np.testing.assert_array_equal(packet[:,0,:161],packet[:,1,:161])
    f,g,m=files(tag)
    save(f,cmd=cmd,packet=packet,ref=ref)
    save(g,params=parameters,extra=amplitude,noise=noise[:,168:],state=np.stack(outcomes,1),past=np.stack(logs,1))
    write(m,dict(seen=sha(f),hidden=sha(g),spec=SPEC[tag],tier=TIER[tag],program=kind,
          seed=SPEC[tag][0],parents=n,zero=int((amplitude==0.).sum()),source=source()))
    print(tag,kind,n,flush=True)


def get(tag,gold=False):
    f,g,m=files(tag)
    item=read(m)
    assert item["source"]==source()and item["tier"]==TIER[tag] and item["spec"]==list(SPEC[tag])
    h=g if gold else f
    assert sha(h)==item["hidden"if gold else "seen"]
    return load(h)


def encode(tag):
    anchor.setup()
    v=get(tag)
    a=fit37.calibration(v["cmd"][::2,0,:48],v["packet"][::2,0,:48])
    x={"fit_"+k:np.repeat(w,2,0)for k,w in a.items()if k in ("param","score","normalized","residual")}
    for seed in SEEDS:
        feature=anchor.compute(anchor.base.fetch("joint",seed),x,v)
        f,r=profiles(tag,seed)
        save(f,**feature)
        write(r,dict(frozen=anchor.signature(seed),source=source(),input=sha(files(tag)[0]),output=sha(f)))
        print(tag,seed,len(feature["state"][0]),flush=True)


def features(tag,s):
    f,r=profiles(tag,s)
    if tag!=PILOT:
        assert read(FEATURES)["files"][r.name]==sha(r)
    assert read(r)==dict(frozen=anchor.signature(s),source=source(),input=sha(files(tag)[0]),output=sha(f))
    return load(f)


def separate():
    seen,insert=census.census()
    for tag in units.ALL:
        a=units.get(tag)
        insert(a["cmd"],a["packet"][:,0])
    before=len(seen)
    assert before==228704
    checks={}
    for tag in ALL:
        v=get(tag)
        insert(v["cmd"][::2,0],v["packet"][::2,0])
        checks[tag]=sha(files(tag)[-1])
    assert len(seen)==232864
    write(SPLIT,dict(before=before,new=len(seen)-before,total=len(seen),hashes=checks))
    print(before,len(seen),flush=True)


def freeze():
    report={}
    for tag in ALL:
        assert read(SPLIT)["hashes"][tag]==sha(files(tag)[-1])
        for s in SEEDS:
            f,r=profiles(tag,s)
            assert sha(f)==read(r)["output"]and read(r)["source"]==source()
            report[r.name]=sha(r)
    assert len(report)==27
    write(FEATURES,dict(split=sha(SPLIT),files=report,source=source()))
    print(len(report),flush=True)


def graph():
    for k in ALL:
        yield job(k,["branch_data39.py","generate",k],files(k),sources=[Path(original.__file__)])
    for k in ALL:
        yield job("visible_"+k,["branch_data39.py","encode",k],
            [f for s in SEEDS for f in profiles(k,s)],deps=[k],pool="gpu",
            inputs=[anchor.base.files("joint",s)[-1]for s in SEEDS],sources=[Path(anchor.__file__)])
    yield job("split",["branch_data39.py","separate"],[SPLIT],deps=ALL)
    yield job("freeze",["branch_data39.py","lock"],[FEATURES],deps=["split"]+["visible_"+k for k in ALL])


def test():
    params,cmd,ref,noise,amp=sample(PILOT)
    p=params[:,:31]
    z=np.column_stack([p,np.tile([1.,0.],len(p)//2)])
    results=[]
    for kind in u.KINDS:
        for j in range(2):
            raw=original.simulate(kind,p,cmd[:,j])
            y=simulate(kind,z,cmd[:,j])
            for a,b in zip(raw,y,strict=True):
                np.testing.assert_array_equal(a,b)
            mix=simulate(kind,params,cmd[:,j])
            fine=simulate(kind,params,cmd[:,j],sub=8)
            high=abs(mix[1]-fine[1]).max((0,1))
            results.append(dict(kind=kind,arm=j,position_rad=float(high[3]),shaft_Nm=float(high[4])))
            print(kind,j,high[3:5].tolist(),flush=True)
    write(ROOT/"report/branch_plant.json",dict(results=results,history=True,reference=source()))


if __name__=="__main__":
    mode=sys.argv[1]
    if mode=="queue":
        run("branchdata",graph(),dict(cpu=5,gpu=1),reserve=11500,check="--check"in sys.argv)
    elif mode=="test":
        test()
    elif mode=="separate":
        separate()
    elif mode=="lock":
        freeze()
    else:
        {"generate":generate,"encode":encode}[mode](sys.argv[2])
