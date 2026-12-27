"""Dimensional audit: mechanical rescaling inside RK4, with a separate unscaled fixture."""
from base39 import *
import ctypes as ct
import fcntl
import subprocess as sp
from functools import lru_cache
import dual_data39 as before
from dual_data39 import u,SPEC,fit37,SIGMA
from jobs39 import job,run

G=OUT/"scale"
for folder in ("kernel","input","anchor","pred","actual","report"):
    (G/folder).mkdir(parents=True,exist_ok=True)
PILOT="unit_pilot"
TEST=tuple(f"unit{j}"for j in range(8))
ALL=(PILOT,*TEST)
KINDS={PILOT:"jitter"}
SPEC[PILOT]=(3912099,64,160,"external_mix")
for j,key in enumerate(TEST):
    KINDS[key]=u.KINDS[j%4]
    SPEC[key]=(3912100+j,512,160,"external_mix"if j>=4 else "external")
SCALES=np.array([1.,2.,1.35])
WIDTH=.10
CONDITIONS=("hold","oscillate")
WINDOWS=((20,20),(100,80),(400,100))


def code(kind):
    # The controller maps radians to amperes. Its effective Kp/Kt and Kd/Kt stay fixed.
    s=u.code(kind)
    change=u.basic.replace_once
    s=change(s,"back,gain,band;","back,gain,band,unit;")
    s=change(s,"param+i*31; Model m0=before(p),m1=after(m0,p);",
       """param+i*33; Model m0=before(p),m1=after(m0,p);
   const double factor=p[31],fixture=p[32];
   auto scale_machine=[&](Model& a){
     a.unit=factor;
     a.j*=factor; a.j2*=factor; a.k*=factor; a.c*=factor;
     a.f*=factor; a.drag*=factor; a.coupling/=factor;
     a.external=a.external*factor+fixture;
   };
   scale_machine(m0);scale_machine(m1);""")
    s=change(s,"min(2.,abs(torque))*(.6+.4*inertia/.012)",
       "min(2.*unit,abs(torque))*(.6+.4*inertia/(.012*unit))")
    s=change(s,"(.6*x.i-torque-.025*x.v)/.00145",
         "(.6*unit*x.i-torque-.025*unit*x.v)/(.00145*unit)")
    s=change(s,"(torque-.055*x.w-dry-drag*x.w*slip-external)/inertia",
         "(torque-.055*unit*x.w-dry-drag*x.w*slip-external)/inertia")
    return change(s,"void integrate38(","void calibrated39(")


@lru_cache(None)
def library(kind):
    s=code(kind)
    f=G/"kernel"/("scale_"+hashlib.sha256(s.encode()).hexdigest()[:24]+".so")
    with (G/"kernel/build.lock").open("a")as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        if not f.is_file():
            out=f.with_suffix(".tmp")
            sp.run(["g++","-std=c++17","-O3","-ffp-contract=off","-fopenmp",
                "-fPIC","-shared","-x","c++","-","-o",str(out)],input=s,text=True,check=True)
            out.replace(f)
    fn=ct.CDLL(str(f)).calibrated39
    fn.argtypes=[ct.c_int]*5+[ct.c_void_p]*8
    fn.restype=None
    return fn


def physical(kind,z,controls,scale,fixture=0.,x=None,last=None,start=0,sub=4):
    n,h=controls.shape
    assert z.shape==(n,31) and sub in (4,8)and h>0 and kind in u.KINDS
    if x is None:
        x,last=np.zeros((n,10)),np.zeros(n)
    assert x.shape==(n,10)and last.shape==(n,)
    p=np.column_stack((z,np.broadcast_to(scale,n),np.broadcast_to(fixture,n)))
    assert (p[:,31]>0.).all()
    src=[np.ascontiguousarray(a,"d")for a in (p,x,last,controls)]
    dst=[np.empty((n,10)),np.empty((n,h,10)),np.empty((n,h,6)),np.empty((n,h,10))]
    library(kind)(n,h,start,sub,1,*[a.ctypes.data for a in (*src,*dst)])
    assert all(np.isfinite(a).all()for a in dst)
    return dst


def source():
    return {**before.source(),**signed(__file__,u.__file__,u.basic.__file__),
               "kernels":{k:hashlib.sha256(code(k).encode()).hexdigest()for k in u.KINDS}}


def inputs(tag):
    return [G/"input"/(tag+s)for s in (".visible.npz",".plant.npz",".json")]


def calibrated(tag):
    return [G/"input"/(tag+s)for s in (".cal.npz",".cal.json")]


def anchors(tag):
    return [G/"anchor"/(tag+s)for s in (".current.npz",".effort.npz",".json")]


def factors(scale):
    return (np.array([1.]*9+[scale]),np.array([1.]*4+[scale]+[1.]*4+[scale]),
         np.array([1.,1.,scale,scale**2,1.,1.]))


def devices(tag):
    assert tag in ALL
    z,u0,_,goal,noise,*_=u.basic.design(tag)
    p=u.devices(tag,z,KINDS[tag])[1::2]
    assert (abs(p[:,23])>=.04).all()and(p[:,16]<160).all()
    return p,u0[1::2],goal[1::2,:20],noise[1::2,:180]


def generate(tag):
    p,cmd,ref,noise=devices(tag)
    kind=KINDS[tag]
    original=u.simulate(kind,p,cmd,grid=True,states=True)
    variations=[]
    stats=[]
    for scale in SCALES:
        x,w,g,h=physical(kind,p,cmd,scale)
        a,b,r=factors(scale)
        expected=[original[0]*a,original[1]*b,original[2]*r,original[3]*a]
        all0=[x,w,g,h]
        delta=[float(abs(left-right).max())for left,right in zip(all0,expected,strict=True)]
        if scale in (1.,2.):
            assert max(delta)==0.,delta
        rx=u.basic.ref.receive(w,noise[:,:160])
        same=(rx==u.basic.ref.receive(original[1],noise[:,:160])).all((1,2))
        stats.append(dict(scale=float(scale),max_delta=delta,same=int(same.sum()),parents=len(cmd)))
        variations.append(dict(x=x,pack=rx,past=w[...,:6]))
    assert stats[0]["same"]==stats[1]["same"]==len(p)
    a,b,m=inputs(tag)
    save(a,cmd=cmd,ref=ref,packet=np.stack([z["pack"]for z in variations],1))
    save(b,z=p,noise=noise[:,160:],state=np.stack([z["x"]for z in variations],1),
         past=np.stack([z["past"]for z in variations],1))
    write(m,dict(view=sha(a),truth=sha(b),source=source(),spec=SPEC[tag],driver=kind,checks=stats))
    print(tag,kind,stats,flush=True)


def get(tag,gold=False):
    a,b,m=inputs(tag)
    record=read(m)
    assert record["source"]==source() and record["spec"]==list(SPEC[tag])
    assert record["driver"]==KINDS[tag]
    f=b if gold else a
    assert record["truth"if gold else "view"]==sha(f)
    return load(f)


def fit(tag):
    fit37.motor.setup()
    a=get(tag)
    # Calibrate unique identical prefixes exactly once. No prior depends on a hidden unit.
    n=len(a["cmd"])
    history=np.concatenate((np.repeat(a["cmd"][:,None,:48,None],3,axis=1),a["packet"][:,:,:48]),-1)
    _,unique,undo=np.unique(history.reshape(3*n,-1),axis=0,return_index=True,return_inverse=True)
    assert n<=len(unique)<=2*n
    views=history.reshape(3*n,48,4)[unique]
    estimates=fit37.calibration(views[...,0].copy(),views[...,1:].copy())
    arrays={"fit_"+k:z[undo.ravel()].reshape(n,3,*z.shape[1:])for k,z in estimates.items()
                if k in ("normalized","residual","score","param")}
    f,r=calibrated(tag)
    save(f,**arrays)
    write(r,dict(view=sha(inputs(tag)[0]),cal=sha(f),source=source(),unique=len(unique)))
    print(tag,n,len(unique),flush=True)


def prior(tag):
    f,r=calibrated(tag)
    q=read(r)
    assert q["cal"]==sha(f)and q["source"]==source()and q["view"]==sha(inputs(tag)[0])
    return load(f)


def estimate(signal):
    assert signal.shape[-2:]==(2,400)
    values=[]
    for end,width in WINDOWS:
        y=signal[...,end-width:end].mean(-1)
        raw=.6*(y[...,0]-y[...,1])
        coefficient=np.divide(2.*WIDTH,raw,out=np.full_like(raw,1.5),where=raw>0.)
        values.append(np.stack([coefficient.clip(1.,2.),coefficient,raw],-1))
    return np.stack(values,-2)


def fixture(tag,sub=4,selected=None):
    # Both trials start from reset latent state, with the current mechanical and controller parameters.
    seed,n=SPEC[tag][:2]
    p=get(tag,True)["z"]
    if selected is not None:
        p=p[:selected]
    n=len(p)
    current=[]
    burden=[]
    for s in SCALES:
        readings=[]
        effort=[]
        for j,mode in enumerate(CONDITIONS):
            cmd=np.zeros(400)if j==0 else .012*np.sin(2.*np.pi*np.arange(400)/20.)
            obs=[]
            grid=[]
            for k,torque in enumerate([WIDTH,-WIDTH]):
                z,y,g,_=physical(KINDS[tag],p,np.broadcast_to(cmd,(n,400)),s,torque,start=160,sub=sub)
                # Independent signs and matched devices across physical units. Only the delivered current is visible.
                rng=np.random.default_rng([391205,seed,j,k])
                i=u.basic.ref.receive(y,rng.normal(size=(n,400,3))*SIGMA)[:,:,2]
                obs.append(i)
                cells=[]
                for end,_ in WINDOWS:
                    h=g[:,:end]
                    cells.append(np.column_stack((h[:,:,0].max(1),h[:,:,1].mean(1)**.5,
                       h[:,:,2].max(1),h[:,:,3].mean(1)**.5,.02*h[:,:,1].sum(1))))
                grid.append(np.stack(cells,axis=1))
            readings.append(np.stack(obs,axis=1))
            effort.append(np.stack(grid,axis=1))
        current.append(np.stack(readings,axis=1))
        burden.append(np.stack(effort,axis=1))
    return np.stack(current,axis=1),np.stack(burden,axis=1)


def anchors_run(tag):
    current,energy=fixture(tag)
    assert current.shape==(SPEC[tag][1],3,2,2,400)
    assert energy.shape==(SPEC[tag][1],3,2,2,3,5)
    a,b,m=anchors(tag)
    save(a,reading=current,estimate=estimate(current))
    save(b,energy=energy)
    write(m,dict(signal=sha(a),burden=sha(b),source=source(),parameters=sha(inputs(tag)[-1])))
    print(tag,len(current),flush=True)


def read_anchor(tag,physical_output=False):
    a,b,r=anchors(tag)
    assert read(r)==dict(signal=sha(a),burden=sha(b),source=source(),parameters=sha(inputs(tag)[-1]))
    return load(b if physical_output else a)


if __name__=="__main__":
    mode=sys.argv[1]
    tag=sys.argv[2]
    {"create":generate,"anchor":anchors_run,"fit":fit}[mode](tag)
