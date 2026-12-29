"""Retain 48 optimization variables; change when they act.
The full nonlinear execution still receives the true 33 low-level feedback calls.
"""
from dx_control import *

BASES=("early","dots","linear","hinge","wide")
SCODE=CFILES+("dx_spline.py",)
EMPTY=np.zeros((L,6))
def basis(kind):
    assert kind in BASES
    b=np.zeros((L,8))
    if kind=="early":b[:8]=np.eye(8)
    elif kind=="dots":b[[0,1,2,3,5,8,14,17]]=np.eye(8)
    else:
        # Last knot has zero value, enforcing complete return to original feedback.
        k={"linear":(0,1,2,3,5,8,14,17,21),"hinge":(0,1,2,3,6,13,16,19,23),
           "wide":(0,1,2,3,7,14,18,23,27)}[kind]
        for j in range(8):b[:,j]=np.interp(np.arange(L),k,np.eye(9)[j])
    assert np.all(b[-6:]==0.)and np.all(b.sum(1)<=1.+1.e-12)
    return b

def basis_source():
    src=more_source()
    for key,val in (("if(tick-start<8)u[j][(tick-start)*6+j]+=1.;",
                     "for(int i=0;i<8;++i)u[j][6*i+j]+=feedback[1+i];"),
                    ("input=plan+13*n;","input=plan+21*n;")):
        assert src.count(key)==1
        src=src.replace(key,val)
    return src

@lru_cache(None)
def splinefn():
    text=basis_source()
    flags=["-O3","-march=native","-mprefer-vector-width=512","-fno-math-errno","-fno-trapping-math",
           "-ffp-contract=fast","-std=c++17","-Werror","-Wall","-Wextra","-fPIC","-shared"]
    key=hashlib.sha256((text+str(flags)).encode()).hexdigest()[:22]
    root=ROOT/"kernel";root.mkdir(exist_ok=True,parents=True)
    path=root/("spline"+key+".so")
    with (root/"build.lock").open("a")as f:
        fcntl.flock(f,fcntl.LOCK_EX)
        if not path.exists():
            tmp=path.with_suffix(f".temp{os.getpid()}")
            sp.run(["g++",*flags,"-x","c++","-","-o",str(tmp)],input=text,text=True,check=True)
            tmp.replace(path)
    fn=ct.CDLL(str(path)).bundle
    fn.argtypes=library_fast().argtypes
    fn.restype=ct.c_int
    return fn

def expansion_plan(d,co,par,snap,B,fb=.18,refresh=5):
    x,u=[np.copy(a,order="C")for a in snap]
    plan=np.zeros((T,21))
    plan[:,:13]=next_law(d,EMPTY,fb)
    assert B.shape==(L,8)
    plan[1:,13:]=B
    assert x.shape==(42,)and u.shape==(6,)and par.shape==(109,)and co.shape==(N,CELLS)
    assert d["xyz"].shape==(50*L,3)
    score=np.empty((3,25));J=np.empty((3,25,48));local=np.zeros((5*L,12,49))
    def addr(a):
        if a is None:return None
        assert a.flags.c_contiguous and a.dtype==np.float64
        return a.ctypes.data
    rc=splinefn()(48,addr(par),addr(co[P:]),addr(plan),T,1,2,refresh,
                 *[addr(a)for a in (x,u,d["xyz"],None,None,score,J,local,None)])
    if rc:raise ArithmeticError("spline tangent rejected "+str(rc))
    return score,J,local

def propose(d,co,p,snap,kind="linear",multiple=True,guard=0.,weight=None,steps=STRIDE,refresh=5,feature=None):
    B=basis(kind)
    y,J,regions=feature if feature is not None else expansion_plan(d,co,p,snap,B,refresh=refresh)
    A,b,c=problem(y,J,regions if multiple else None,guard=guard)
    vectors,margin=choose_directions(A,b,c,weight)
    best=EMPTY
    expected=0.;dose=0.;count=0;accepted=np.zeros_like(y)
    for v in vectors:
        direction=B@v.reshape(8,6)
        for scale in steps:
            a=scale*direction
            guess=simulate(p,co[P:],next_law(d,a),1,snap,d["xyz"],refresh=refresh)
            diff=guess["score"]-y
            count+=1
            if admissible(diff):
                merit=min(-diff[:,0])
                if merit>expected:best=a;dose=scale;expected=merit;accepted=diff
                break
    return dict(action=best,delta=accepted,expected=expected,dose=dose,checked=count,margin=margin,rows=len(A))
