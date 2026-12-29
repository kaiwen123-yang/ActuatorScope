"""A fresh nonlinear (not local-tangent) branch replay for the shaper comparison."""
from dx_bench import metrics,VARS,Continuation
from dx_mixture import *

MF=MFILES+("dx_bench.py","dx_ratemetrics.py")
K_RANGE=len(EVAL_SHAPES)
CODES=("P1","P1_action","P2","P2_action","P2_joint")
LINK=(0,0,1,2,0)

def coupled_source(hard):
    code=source()
    key='extern "C" int dx_step'
    shaper=(SRC/"dx_rate.inc").read_text()
    assert code.count(key)==1
    code=code.replace(key,"inline double sign(double y){return double(y>0)-double(y<0);}\n"+shaper+"\n"+key)
    beg=code.index("double ds=hz[j]*drift;");end=code.index("dz[32+j]=ds;",beg)
    return code[:beg]+f"double ds=shape_law(drift,hz[j],speed[j],dead[j],asym[j],{float(hard)}).rate;"+code[end:]

@lru_cache(None)
def full_plant(hard):
    folder=ROOT/"kernel"
    text=coupled_source(hard)
    root=Path(mj.__file__).parent
    path=folder/("coupled"+hashlib.sha256((text+mj.__version__).encode()).hexdigest()[:20]+".so")
    folder.mkdir(exist_ok=True,parents=True)
    with (folder/"build.lock").open("a")as f:
        fcntl.flock(f,fcntl.LOCK_EX)
        if not path.exists():
            tmp=path.with_suffix(f".tmp{os.getpid()}")
            sp.run(["g++","-O3","-ffp-contract=off","-std=c++17","-Werror","-Wall","-Wextra","-shared","-fPIC",
                    "-I"+str(root/"include"),"-Wl,-rpath,"+str(root),"-x","c++","-","-x","none",
                    str(root/"libmujoco.so.3.3.0"),"-o",str(tmp)],input=text,text=True,check=True)
            tmp.replace(path)
    fn=ct.CDLL(str(path)).dx_step
    fn.argtypes=kernel().argtypes;fn.restype=ct.c_int
    return fn

class ResponseArm(Continuation):
    def __init__(self,q,z,mode,hard=False):
        m,delta,p,_=decode(z[:49],3)
        if mode>=1:p[5]=1.4+1.15*z[49:55]
        if mode==2:
            p[6]=.0009*(1.+z[55:61]);p[7]=.4*z[61:67]
        delay=BASE+2.+2.*z[25:31]
        base=np.floor(delay).astype(int)
        self.rem=delay-base
        Device.__init__(self,q,delta,m,(p,base))
        self.fn=full_plant(hard)
        self.prev=q.copy()

def simulate_estimate(d,z,mode,hard=False):
    # No hidden disturbances or future codes, even if the previous telemetry is identical.
    obj=ResponseArm(d["q"],z,mode,hard)
    obs=obj.step(np.repeat(d["u"][:-1],50,0),env_for(0,CUT))
    state=obj.state()
    e=env_for(0,T*50+1)
    ys=[]
    for a,f in zip(d["changes"],d["gain"]):
        v,cmd,flags=issue(d,obj,state,e,None,a,f)
        ys.append(labels(v))
    return np.stack(ys)

def score_shape(pred,y):
    assert pred.shape==y.shape and len(y)%K_RANGE==0
    a=(pred-y).reshape(-1,K_RANGE,8,T,54)
    closed=a[:,:,2:]
    delta=closed[:,:,1:]-closed[:,:,:1]
    mix=delta-delta[:,LINK]
    return np.stack([metrics(v)for v in (a[:,:,:2],a[:,:,1:2]-a[:,:,:1],closed,delta,mix)],2)

def exact_check(seed,i):
    err=[]
    for f in ("memory","rate","play"):
        d,o,s,past,e,eta=hidden_init(seed,i,f,i%2)
        p,_=program(seed,i,f)
        z=np.zeros(67);z[:49]=aligned(seed,i,"memory")[0]
        if f!="memory":z[49:55]=(p[5]-1.4)/1.15
        if f=="play":z[55:61]=p[6]/.0009-1.;z[61:67]=p[7]/.4
        d["changes"]=np.zeros((1,8,6));d["gain"]=np.array([.18])
        y=simulate_estimate(d,z,("memory","rate","play").index(f),True)[0]
        v,_,_=issue(d,o,s,e,None)
        err.append(float(abs(y-labels(v)).max()))
    return err
