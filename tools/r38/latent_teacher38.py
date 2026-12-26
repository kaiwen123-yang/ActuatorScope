"""Training-only latent coordinates. The diagnostic teacher is not imported by the observer."""
import ctypes as ct
import fcntl
import hashlib
import subprocess as sp
import sys
import numpy as np
from core38 import D,DOC,SPEC,TRAIN,raw,checked,read,write,load,save,sha,signed
from latent_data38 import N,LEARN,VALID,EXTRA
import plant38

ALLOWED=(*LEARN,VALID[0],"pilot","pilot_shift")
# This addition only saves an existing RK4 state. It never changes the integration.
SOURCE=plant38.replace_once(plant38.CPP,"S* end, double* wave, double* cost){",
    "S* end, double* wave, double* cost,S* states){")
SOURCE=plant38.replace_once(SOURCE,"prev=u[at];","states[at]=x;prev=u[at];")


def path(z,u):
    n,L=u.shape
    out=np.zeros((n,L,10),"d")
    x=np.zeros((n,10),"d")
    state=np.empty_like(out)
    so=N/"tmp"/("teacher_"+hashlib.sha256(SOURCE.encode()).hexdigest()[:20]+".so")
    with (N/"tmp/compile.lock").open("a") as lk:
        fcntl.flock(lk,fcntl.LOCK_EX)
        if not so.exists():
            tmp=so.with_suffix(".part")
            sp.run(["g++","-O3","-fopenmp","-ffp-contract=off","-std=c++17","-fPIC","-shared",
                    "-x","c++","-","-o",str(tmp)],input=SOURCE,text=True,check=True)
            tmp.replace(so)
    fn=ct.CDLL(str(so)).integrate38
    fn.argtypes=[ct.c_int]*5+[ct.c_void_p]*8
    fn.restype=None
    args=[np.ascontiguousarray(a,"d") for a in (z,x,np.zeros(n),u,np.empty_like(x),out,np.empty(0),state)]
    fn(n,L,0,4,0,*[a.ctypes.data for a in args])
    assert np.isfinite(out).all() and np.isfinite(state).all()
    return state,out


def targets(z,states,clock):
    # Zero, positive, negative external torque crossed with light/heavy inertia.
    pre=np.array([0,1,2,3,4,5,6,7,8,9,10,12,13,14,17,23])
    post=np.array([15,19,20,3,18,21,22,7,8,9,10,12,13,14,17,23])
    after=clock[None,:]>=z[:,16,None]
    prev=z[:,pre].copy()
    prev[:,-1]=0.
    p=np.where(after[...,None],z[:,None,post],prev[:,None,:])
    # A third, fast bristle from the reference object is folded into the second one.
    x=states[:,:,:8].copy()
    x[:,:,7]+=(states[:,:,8]-x[:,:,7])*z[:,11,None]
    truth=np.concatenate([x,p],axis=-1)
    j,external=p[:,:,0],p[:,:,-1]
    labels=(j>=.0105).astype(int)+2*(external>0.)+4*(external<0.)
    assert set(np.unique(labels))<=set(range(6))
    return truth.astype("f"),labels.astype("int8")


def create(tag):
    assert tag in ALLOWED
    v=checked(tag,"visible",("cmd","packet"))
    a=checked(tag,"teacher",("z","x","past","noise"))
    L=SPEC[tag][2]
    state,tape=path(a["z"],v["cmd"])
    np.testing.assert_array_equal(tape[:,:,:6].astype("f"),a["past"])
    np.testing.assert_array_equal(state[:,-1],a["x"])
    # Every fourth delivered packet, always including the last, independent of branch labels.
    ticks=np.arange(L-1,47,-4)[::-1]
    truth,label=targets(a["z"],state[:,ticks],ticks)
    assert truth.shape==(2*SPEC[tag][1],len(ticks),24)
    assert not (truth[::2,:,-1]!=0).any()
    if tag=="pilot_shift":
        np.testing.assert_array_equal(truth[::2],truth[1::2])
    f=N/"blocks"/(tag+".npz")
    save(f,target=truth,classes=label,ticks=ticks)
    meta=read(raw(tag,"index"))
    write(f.with_suffix(".json"),dict(sources=signed(__file__,plant38.__file__),sha=sha(f),
          version=meta["teacher"],visible=meta["visible"],ticks=len(ticks),parents=SPEC[tag][1],
          end_classes=np.bincount(label[:,-1],minlength=6).tolist()))
    print(tag,truth.shape,flush=True)


def verify():
    entries={}
    for tag in ALLOWED:
        p=N/"blocks"/(tag+".npz")
        meta=read(p.with_suffix(".json"))
        assert meta["sha"]==sha(p) and meta["sources"]==signed(__file__,plant38.__file__)
        assert meta["version"]==sha(raw(tag,"teacher")) and meta["visible"]==sha(raw(tag))
        entries[tag]=meta
    summed=np.sum([entries[k]["end_classes"] for k in LEARN],0)
    assert summed.sum()==131072
    write(N/"results/targets.json",dict(rows=len(entries),parents=int(summed.sum()//2),
          histogram=summed.tolist(),data=sha(N/"results/split.json"),blocks=entries))
    print("verified targets",len(entries),summed)


def graph():
    from queue38 import add,test
    g={}
    jobs=[]
    for tag in ALLOWED:
        job="ntarget_"+tag
        jobs.append(job)
        add(g,job,["latent_teacher38.py",tag],[f"latent/blocks/{tag}.{s}"for s in ("npz","json")],
            ["n_unique"],cpu=3,disk=24,sources=("latent_data38.py","plant38.py"))
    add(g,"n_targets",["latent_teacher38.py","verify"],["latent/results/targets.json"],jobs,
        sources=("latent_data38.py","plant38.py"))
    print(len(g),test({**read(DOC/"latent_data.json"),**g})-256)
    write(DOC/"latent_targets.json",g)


if __name__=="__main__":
    a=sys.argv[1]
    if a=="graph":
        graph()
    elif a=="verify":
        verify()
    else:
        create(a)
