"""Late re-anchoring at the last permissible packet, analytic trajectory derivatives.
Generated kernel changes are local to this version; the legacy 44-interval code is untouched.
"""
from functools import lru_cache
import ctypes as ct,fcntl,hashlib,subprocess as sp
from zk_io import *
from mx_flow import DIR,verify
from mx_zkstate import STATEFILES,predict,ensemble,INIT,label
from dx_horizon import expansion_by_stamp,horizon_fn
from dx_surrogate import controller_source
from dx_replan import positions_for
from dx_hnoise import draw_scenarios
from jx_control import HYPOTHESES
from kv_learn import intervals
from kv_feedback import combine
import os,time
PORT=STATEFILES+("zk_forecast.py","dx_horizon.py","dx_surrogate.py","dx_contact_step.cpp","dx_rate.inc",
      *tuple(DIR/"zkstate"/label("joint",s)/"done.json"for s in INIT))
@lru_cache(None)
def kernel():
    cw=tuple(np.load(verify(DIR/"jxcal2/fuse")/"params.npz")["effects"])
    src=controller_source(cw)
    for a,b,n in [("noise[44][12]","noise[39][12]",1),("n<44;++n","n<39;++n",1),
        ("n+1<44","n+1<39",1),("n<34;","n<29;",1),("1300.:2200.","1050.:1950.",1),
        ("loss/1300.","loss/1050.",1),("time<1300","time<1050",2),("time>=1900","time>=1650",1),
        ("log+2200*32+time*15*K","log+1950*32+time*21*K",1),
        ("h[(9+a1)*K+l]=v.tm[a1][l];","h[(9+a1)*K+l]=v.tm[a1][l]; h[(15+a1)*K+l]=v.u[a1][l];",1)]:
        assert src.count(a)==n,a
        src=src.replace(a,b)
    flags=["-O3","-std=c++17","-march=native","-mprefer-vector-width=512","-fno-math-errno",
           "-fno-trapping-math","-ffp-contract=fast","-Werror","-Wall","-Wextra","-fPIC","-shared"]
    root=DIR.parent/"kernel";root.mkdir(exist_ok=True)
    dst=root/("zk"+hashlib.sha256((src+str(flags)).encode()).hexdigest()[:22]+".so")
    with (root/"build.lock").open("a")as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        if not dst.exists():
            tmp=dst.with_suffix(f".build{os.getpid()}")
            sp.run(["g++",*flags,"-x","c++","-","-o",str(tmp)],input=src,text=True,check=True)
            tmp.replace(dst)
    fn=ct.CDLL(str(dst)).touchsolve;fn.argtypes=horizon_fn(20).argtypes;fn.restype=ct.c_int
    return fn
def belief(d,nets):
    return tuple(x[0,0].astype(float)for x in predict({k:v[None,None]for k,v in d.items()if k in ("obs","per","diag","memory")},nets))
def surface(a,d,pred=None):
    if pred is None:return np.r_[d["mat"],0.,0.,0.]
    off,lk,damping,beta,rho=pred[6:11]
    sign=np.sign(a.ref["request"][2250,0]-a.ref["center"][0])
    return np.array([d["nominal"]+np.clip(off,-1.8,1.8)*.001,900.*np.exp(np.clip(lk,-.82,.55)),
          np.clip(10.+6*damping,3.,16.),np.clip(beta,0.,.86),np.clip(rho,-.62,.62),
          a.ref["center"][0]+sign*.006,sign/.0012])
def scene(a,d,shift,mat,revision=None):
    # The previous command is u24, already committed. No later observations enter.
    assert a.ctrl.pi.step==25 and len(d["cmd"])==25
    src=a.obs.filter.obs.device.o;obj=ResponseArm(a.ref["q"],a.coef,a.j,True)
    obj.restore(src.state());obj.fn=predicted_contact();obj.sub=2
    if revision is not None:
        dx=revision[11:53]
        obj.x[:30]+=dx[:30];obj.x[32:44]+=dx[30:]
    gain=np.clip(1.+np.asarray(shift),.55,1.55)
    obj.args[0][30:36]*=gain
    obj.step(a.ctrl.pi.last,environments(mat[:4],50))
    par=model_vector(a.geom,a.coef,a.j,True);par[30:36]*=gain
    return par,snapshot(obj)
def make(a,d,shift,mat,revision=None,co=None,trend=None):
    par,initial=scene(a,d,shift,mat,revision)
    p=a.ctrl.pi;r=a.ref
    if co is None:co=expansion_by_stamp(r,25)
    if trend is None:trend=np.full(39,a.ctrl.adjust)
    plan=np.column_stack([p.preview[24:63]+positions_for(a.ctrl.offset[25:],trend),r["axis"][25:]])
    plan[0,:6]=p.committed
    ctrl=np.r_[p.ki,p.lateral,r["map"][:,:2].ravel(),p.mass,np.zeros(39*12)]
    pack=(par,mat,ctrl,co,r["request"][1250:],p.last,initial)
    args=tuple(np.ascontiguousarray(x,dtype="d")for x in pack)
    assert [a.size for a in args]==[128,7,483,co.size,7800,6,42] and co.shape[0]==39
    return dict(args=args,plan=np.ascontiguousarray(plan,dtype=float),integral=p.integral)
def noise(scene,eta):
    p,m,c,*rest=scene["args"]
    assert eta.shape==(39,12)
    return dict(scene,args=(p,m,np.r_[c[:15],eta.ravel()],*rest))
def sim(w,mv=None,basis=None,log=False,sub=2,refresh=3):
    p,s,c,co,goal,last,x=w["args"]
    plan=w["plan"]
    if mv is not None:
        assert mv.shape==(39,6)
        plan=plan.copy();plan[:,:6]+=mv
    y=np.empty(31);G=pk=None;store=None
    if basis is not None:
        assert basis.shape==(39,8)
        G=np.zeros((30,48));pk=np.zeros((195,13,49))
    if log:store=np.zeros(1950*(32+21*48*(basis is not None)))
    def ptr(t):
        if t is None:return None
        assert t.flags.c_contiguous and t.dtype==np.float64
        return t.ctypes.data
    rc=kernel()(*map(ptr,(p,s,c,co,goal,plan,basis,last,x)),w["integral"],sub,refresh,*map(ptr,(y,G,pk,store)))
    if rc or not np.isfinite(y).all():raise ArithmeticError((rc,y[:4]))
    h=store[:1950*32].reshape(1950,32)if log else None
    deriv=store[1950*32:].reshape(1950,21,48)if log and G is not None else None
    return dict(y=y,G=G,segments=pk,h=h,jac=deriv)
def wave(h,goal):
    y=np.column_stack((h[:,0]-goal[:,3],(h[:,3:5]-goal[:,:2])*1000.,h[:,12:24]))
    top=np.column_stack((h[:,0],abs(h[:,12:24])))
    return intervals(combine(y,top,h[:,6:12]))
def controls(v):return v["h"][::50,6:12]
def flags(y,base,past):
    # Check the complete peak via the common past and compare RMS only in the variable suffix.
    change=y-base
    change[...,PEAK]=np.maximum(y[...,PEAK],past)-np.maximum(base[...,PEAK],past)
    return change
PEAK=np.r_[4,18:30]
def support(a,d):
    xy=d["per"][:,:,0]+a.ref["start"]
    force=d["est"][:,0];amps=d["meas"][:,6:];tau=d["est"][:,7:]
    return np.maximum(0.,np.r_[abs(force).max(),abs(amps).max(0),abs(tau).max(0)])
def space(a,d,nets):
    v,s=belief(d,nets);co=expansion_by_stamp(a.ref,25)
    return make(a,d,v[:6],surface(a,d,v),v,co)
