"""DX analytic shaper derivatives and synthesis, separate from the execution generator."""
from dx_spline import *
import re

SHAPES=("memory","bounded","asymmetric")
HDIMS=(49,55,67)
COLUMNS=np.r_[STEP_COLS,np.full(6,1.15),np.full(6,.0009),np.full(6,.40)]
VF=SCODE+("dx_rate.py","dx_rate.inc")
def rate_source():
    text=basis_source()
    text=re.sub(r"\b56\b","72",text)
    text=re.sub(r"\b49\b","67",text)
    def patch(old,new,times=1):
        nonlocal text
        assert text.count(old)==times,old
        text=text.replace(old,new)
    patch("double mass;","double mass;V limit,dead,skew;double hard;")
    patch("109*sizeof(double)","128*sizeof(double)")
    patch("struct Tape{",(SRC/"dx_rate.inc").read_text()+"\nstruct Tape{\n    Shaper shape[6];")
    patch("dx[30+i]=p.hz[i]*(u[i]-z);","""a.shape[i]=shape_law(u[i]-z,p.hz[i],p.limit[i],p.dead[i],p.skew[i],p.hard);
        dx[30+i]=a.shape[i].rate;""")
    patch("dx[j+30][l]=c*(eff[j][l]-v[j+30][l]);",
          "dx[j+30][l]=a.shape[j].drift*(eff[j][l]-v[j+30][l]);")
    patch("if(c>0.)dx[j+30][31+j]+=u0[j]-state[j+30];","""(void)u0;
                if(c>0.)dx[j+30][31+j]+=a.shape[j].hz;
                dx[j+30][49+j]+=a.shape[j].limit;
                dx[j+30][55+j]+=a.shape[j].dead;
                dx[j+30][61+j]+=a.shape[j].skew;""")
    patch("(ticks-start)*12*50+(n-start)*12*50","(ticks-start)*12*68+(n-start)*12*68")
    patch("more+j*50","more+j*68")
    patch("more+(6+j)*50","more+(6+j)*68")
    return text

@lru_cache(None)
def ratefn():
    text=rate_source()
    flags=["-O3","-march=native","-mprefer-vector-width=512","-fno-math-errno","-fno-trapping-math",
           "-ffp-contract=fast","-std=c++17","-Werror","-Wall","-Wextra","-fPIC","-shared"]
    key=hashlib.sha256((text+str(flags)).encode()).hexdigest()[:22]
    root=ROOT/"kernel";root.mkdir(exist_ok=True,parents=True)
    path=root/("rate"+key+".so")
    with (root/"build.lock").open("a")as f:
        fcntl.flock(f,fcntl.LOCK_EX)
        if not path.exists():
            tmp=path.with_suffix(f".temp{os.getpid()}")
            sp.run(["g++",*flags,"-x","c++","-","-o",str(tmp)],input=text,text=True,check=True)
            tmp.replace(path)
    ans=ct.CDLL(str(path)).bundle
    ans.argtypes=library_fast().argtypes;ans.restype=ct.c_int
    return ans

def model_vector(geo,z,mode,hard=False):
    assert 0<=mode<3 and z.shape==(67,)
    p=params(geo.q0,z[:49],3,geo)
    limit=1.40+1.15*z[49:55]if mode else np.zeros(6)
    stop=.0009*(1.+z[55:61])if mode==2 else np.zeros(6)
    alpha=.4*z[61:67]if mode==2 else np.zeros(6)
    return np.concatenate([p,limit,stop,alpha,[float(hard)]])

def forecast_native(p,co,plan,offset,job=0,initial=None,xyz=None,B=None,refresh=5,sub=2,traces=False):
    assert job in (0,48,72)
    n=len(plan);b=n-offset
    assert 0<=b<=n and plan.shape==(n,13)
    assert co.shape==(n,CELLS)and p.shape==(128,)
    final=np.zeros((n,21))
    final[:,:13]=plan
    if job==48:
        assert b>11 and B.shape==(b,8)and xyz is not None
        final[offset:,13:]=B
    if xyz is not None:assert xyz.shape==(50*b,3)
    if initial is None:initial=reset(p)
    x,u=[np.copy(a,order="C")for a in initial]
    assert x.shape==(42,)and u.shape==(6,)
    y=np.empty((n,12));cmd=np.empty((n,6))
    tr=np.empty((50*n,80))if traces else None
    score=np.empty((3,25))if xyz is not None else None
    J=other=None
    if job==48:
        J=np.empty((3,25,48))
        other=np.zeros((b*5,12,49))
    if job==72:other=np.zeros(n*12*67+2*b*12*68)
    def addr(a):
        if a is None:return None
        assert a.dtype==np.float64 and a.flags.c_contiguous
        return a.ctypes.data
    rc=ratefn()(job,addr(p),addr(co),addr(final),n,offset,sub,refresh,
                  *[addr(a)for a in (x,u,xyz,tr,y,score,J,other,cmd)])
    if rc:raise ArithmeticError("rate response rejected "+str(rc))
    z=dict(snap=(x,u),obs=y,U=cmd,tr=tr)
    if xyz is not None:z.update(score=score)
    if job==48:z.update(J=J,region=other)
    if job==72:
        H=other[:n*12*67].reshape(n,12,67)
        z["H"]=H*COLUMNS
        if b:
            peak,hidden=other[n*12*67:].reshape(2,b,12,68)
            z["Y"]=np.concatenate([y[offset:],hidden[:,:,0],peak[:,:,0]],1)
            z["D"]=np.concatenate([H[offset:],hidden[:,:,1:],peak[:,:,1:]],1)*COLUMNS
    return z

def derivatives(d,co,geo,z,mode,change,h=4,hard=False,fb=.18):
    p=model_vector(geo,z,mode,hard)
    plan=np.vstack((schedule_open(d["u"][:P]),next_law(d,change,fb)[:1+h]))
    o=forecast_native(p,co[:P+1+h],plan,P+1,72)
    o["D"][:,:,HDIMS[mode]:]=0.
    return o["Y"],o["D"]

def anticipate(geo,co,issued,z,mode,hard=False,refresh=5):
    p=model_vector(geo,z,mode,hard)
    n=len(issued)
    o=forecast_native(p,co[:n],schedule_open(issued),n,72,refresh=refresh)
    dim=HDIMS[mode]
    return factor(o["obs"],o["H"],z,dim,n)

def apply_packet(y,pre,dim):
    v,A,V,prior,n=pre
    assert v.shape==y.shape==(n,12)
    r=((y-v)/TOL).ravel()
    delta=V@(A.T@r-3.*prior)
    t=np.clip(prior+delta,-1.,1.)
    e=r-A@(t-prior)
    z=np.zeros(67);z[:dim]=t
    return dict(z=z,raw=r.reshape(n,12),res=e.reshape(n,12),V=V,proposal=delta,
                value=float(e@e+3*t@t+.5*dim),prior=prior)

def assimilation(obs,prepared):
    return [apply_packet(obs,a,HDIMS[j])for j,a in enumerate(prepared)]

def predictions(geo,co,issued,values,hard=False,refresh=5):
    return [anticipate(geo,co,issued,z,j,hard,refresh)for j,z in enumerate(values)]

def filter_bank(d,co,geo,hard=False,refresh=5):
    z=np.zeros((3,67));packs=[]
    for t in range(START,P+1):
        prepared=predictions(geo,co,d["u"][:t],z,hard,refresh)
        pack=assimilation(d["obs"][1:t+1],prepared)
        z=np.stack([u["z"]for u in pack])
        packs.append(pack)
    return packs
