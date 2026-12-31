"""15-packet estimated world. A change at k>=20 is a possibility, never an observed label at k=14."""
from mx_wgstart import K,EARLY,prefix,load_control,weigh,sw_sample,plant,snapshot
from mx_wgstate import SF,load,single,SEEDS,key
from dx_horizon import expansion_by_stamp,forecast_horizon,replay_horizon,horizon_fn,horizon_source
from dx_surrogate import controller_source
from dx_rate import model_vector
from dx_replan import positions_for
from zk_forecast import surface,ResponseArm,predicted_contact,environments,support,draw_scenarios,flags
from mx_flow import DIR,verify
from functools import lru_cache
from types import FunctionType
import ctypes as ct,hashlib,fcntl,os,numpy as np,subprocess as sp
WG=SF+("wg_world.py","dx_horizon.py","dx_surrogate.py","dx_replan.py","dx_contact_step.cpp","dx_rate.inc",
        "zk_forecast.py","dx_rate.py","dx_hnoise.py",DIR/"jxcal2/fuse/done.json")
START=K+1
T=64-START
@lru_cache(None)
def kernel(mode):
    # Bind the existing fitted feedback formula to the earlier clock without editing any import or source.
    assert START==15 and mode in ("fuse","static")
    cw=tuple(np.load(verify(DIR/"jxcal2/fuse")/"params.npz")["effects"])if mode=="fuse"else(0.,1.,0.,0.,0.)
    scope=dict(controller_source.__globals__,horizon_source=lambda _:horizon_source(START))
    build=FunctionType(controller_source.__code__,scope)
    src=build(cw)
    for a,b in [("mass,noise[49][12];","mass,noise[49][12],factor,when;"),
          ("int solve_contact(const Motor& p,","int solve_contact(const Motor& original,"),
          ("PressureMoments sums;","Motor p=original; PressureMoments sums;"),
          ("for(int n=0;n<49;++n){","for(int n=0;n<49;++n){ if(n==int(law.when))for(int j=0;j<6;++j)p.kp[j]*=law.factor;")]:
        assert src.count(a)==1,a
        src=src.replace(a,b)
    flags=["-O3","-std=c++17","-march=native","-mprefer-vector-width=512","-fno-math-errno",
       "-fno-trapping-math","-ffp-contract=fast","-Werror","-Wall","-Wextra","-fPIC","-shared"]
    root=DIR.parent/"kernel";root.mkdir(exist_ok=True,parents=True)
    dst=root/("wg"+hashlib.sha256((src+str(flags)).encode()).hexdigest()[:20]+".so")
    with (root/"build.lock").open("a")as f:
        fcntl.flock(f,fcntl.LOCK_EX)
        if not dst.exists():
            tmp=dst.with_suffix(f".stage{os.getpid()}")
            sp.run(["g++",*flags,"-x","c++","-","-o",str(tmp)],input=src,text=True,check=True)
            tmp.replace(dst)
    fn=ct.CDLL(str(dst)).touchsolve;fn.argtypes=horizon_fn(15).argtypes;fn.restype=ct.c_int
    return fn
def model(a,d,mu=None,material=False,co=None):
    p=a.ctrl.pi;r=a.ref
    assert p.step==15 and len(d["cmd"])==15
    src=a.obs.filter.obs.device.o
    obj=ResponseArm(r["q"],a.coef,a.j,True);obj.restore(src.state());obj.fn=predicted_contact();obj.sub=2
    mat=surface(a,d,mu if material else None)
    par=model_vector(a.geom,a.coef,a.j,True)
    if mu is not None:
        corr=mu[11:53]
        obj.x[:30]+=corr[:30];obj.x[32:44]+=corr[30:]
        adjust=np.clip(1.+mu[:6],.70,1.30)
        obj.args[0][30:36]*=adjust
        par[30:36]*=adjust
    obj.step(p.last,environments(mat[:4],50))
    initial=snapshot(obj)
    if co is None:co=expansion_by_stamp(r,15)
    packet=dict(start=15,ref=r,mass=p.mass,preview=p.preview.copy(),I=p.integral,last=p.last.copy(),
                next=p.committed.copy(),co=co)
    w=forecast_horizon(packet,par,initial,mat)
    w["plan"][1:,:6]+=positions_for(a.ctrl.offset[16:],np.full(48,a.ctrl.adjust))
    assert np.array_equal(w["plan"][0,:6],p.committed)
    assert p.ki==w["inputs"][2][0]and p.lateral==w["inputs"][2][1]and p.diff==0.
    w["inputs"]=tuple(x.copy(order="C")for x in w["inputs"])
    return w
def variant(base,gain=0.,when=20,noise=None,mode="fuse"):
    assert 20<=when<=22 and abs(gain)<=.3
    p,m,control,*rest=base["inputs"]
    assert control.size==15+T*12
    if noise is None:noise=np.zeros((T,12))
    assert noise.shape==(T,12)
    return dict(base,fn=kernel(mode),inputs=(p,m,np.r_[control[:15],noise.ravel(),1.+gain,when-START],*rest))
def scenarios(base):
    pos=draw_scenarios(T,seed=63012,count=2)
    rows=[variant(base)]
    rows.extend(variant(base,noise=v)for v in pos[1:3])
    rows.extend(variant(base,gain=g)for g in (-.18,.18))
    rows.extend(variant(base,gain=g,when=22,noise=v)for g,v in zip((-.18,.18),pos[3:5]))
    return rows
def check(r,i,m,w):
    s=sw_sample(r,i);a,d=prefix(s,r,i,m,w)
    base=model(a,d);out=replay_horizon(base,tangent=True,trace=True)
    after=replay_horizon(variant(base,mode="static"),tangent=True,trace=True)
    compare={t:float(abs(out[t]-after[t]).max())for t in ("y","g","history","series")}
    assert max(compare.values())<1.e-8,compare
    cmp=[replay_horizon(variant(base,g),trace=True)for g in (0.,-.18,.18)]
    before=max(abs(q["history"][:250]-cmp[0]["history"][:250]).max()for q in cmp)
    later=max(abs(q["history"][250:]-cmp[0]["history"][250:]).max()for q in cmp)
    assert before==0. and later>0.
    return compare,float(before),float(later)
