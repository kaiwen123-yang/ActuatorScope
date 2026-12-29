"""Drive identification under task preload. Simulated telemetry, no real actuator I/O."""
from mx_policy import *
from mx_flow import Task,dep,result,verify,verify_graph
from scipy.linalg import hadamard
import json

FIT_ROOT=3993100
DEV_ROOT=3993101
FRESH_ROOT=3993102
TRAIN_N=2048
DEV_N=128
CHUNK=16
PREP=("natural","plus","minus")
SENSE=np.repeat([.00025,.025],6)
CHANNEL=np.repeat([.0001,.010],6)
ZERO13=np.zeros(13)
ID_FILES=tuple(source_files())+("mx_tasks.py","mx_policy.py")
# 6 balanced columns of an 8 by 8 Hadamard experiment. No rank claim under nonlinear dynamics.
PULSE=.0025*hadamard(8)[:,1:7]
PERIOD_MS=50
WARM=10

def instrument(seed,i):
    q0,_,d=plant.sample(seed,i)
    theta=np.r_[np.random.default_rng([seed,i,730]).uniform(-1.,1.),d[0]/.18,d[1]/.30]
    return q0,theta

def commands(q0,action):
    z=np.zeros((10,6))
    if action:z[2:]=PULSE*(1. if action==1 else -1.)
    return q0+z

def apparatus(q0,theta,shift=False,sub=2):
    delta=np.stack([theta[1:7]*.18,theta[7:]*.30])
    obj=Arm(q0,delta,mass=.4+.2*theta[0],sub=sub,
            delay=plant.DELAY_MS+(np.array([0,1,2,0,1,2])if shift else 0))
    if shift:
        # Unknown to the inverse model. No change to the assembly or model cache.
        obj.args[0][6]*=np.array([1.04,.95,1.07,.96,1.06,.97])
        obj.args[0][7]*=.85
    return obj

def replay(q0,theta,actions,shift=False,keep=False):
    obj=apparatus(q0,theta,shift)
    n=len(actions)*50
    y=obj.step(np.repeat(actions,50,axis=0),env_for(0,n))
    if keep:return obj,y
    samples=np.vstack([y[50::50,:30],obj.x[:30]])
    return np.column_stack((samples[:,12:18],samples[:,24:30]))

def library(q0,actions,theta=None):
    # One nominal evaluation plus a forward difference in each of 13 normalized directions.
    if theta is None:theta=ZERO13
    ref=replay(q0,theta,actions)
    h=1.e-4
    J=np.stack([(replay(q0,theta+u,actions)-ref)/h for u in h*np.eye(13)],-1)
    return ref,J

def project(sensor,ref,J,size=10,theta=None):
    if theta is None:theta=ZERO13
    A=(J[:size]/SENSE[:,None]).reshape(-1,13)
    e=((sensor[:size]-ref[:size])/SENSE).reshape(-1)
    u,s,v=np.linalg.svd(A,full_matrices=False)
    # Centered N(0,1/3) regularizer. Local posterior approximation only.
    step=v.T@((s*(u.T@e)-3*(v@theta))/(s*s+3))
    post=v.T@np.diag(1/(s*s+3))@v
    param=np.clip(theta+step,-1.,1.)
    return dict(z=param,sd=np.sqrt(np.diag(post)),log=np.log1p(np.linalg.norm(A,axis=0)),
                gram=A.T@A,vec=A.T@e,loss=np.mean(e*e),rank=np.sum(s>1),
                info=np.sum(np.log1p(s*s/3.)),sv=s)

def iterate(q0,actions,sensor,z,rounds=2):
    h=z.copy()
    for _ in range(rounds):
        ref,J=library(q0,actions,h)
        h=project(sensor,ref,J,theta=h)["z"]
    return h

def sample(seed,i,shift=False,clean=False):
    q0,truth=instrument(seed,i)
    rng=np.random.default_rng([seed,i,731])
    noise=np.zeros((10,12)) if clean else rng.normal(size=(10,12))*CHANNEL
    array=[]
    for prep in range(3):
        u=commands(q0,prep)
        y=replay(q0,truth,u,shift)+noise
        ref,J=library(q0,u)
        x=project(y,ref,J)
        early=project(y,ref,J,2)
        # The controller may know derivatives of candidate probes prior to using them.
        array.append(dict(**x,q0=q0,u=u-q0,y=y,raw=y-ref,early=early["z"],teacher=truth))
    for k in range(1,3):
        np.testing.assert_array_equal(array[k]["y"][:2],array[0]["y"][:2])
        np.testing.assert_array_equal(array[k]["early"],array[0]["early"])
    block={k:np.array([a[k]for a in array])for k in array[0]}
    assert all(np.isfinite(x).all() for x in block.values())
    return block

def make(seed,start,end,mode,out):
    data=[]
    for i in range(start,end):
        data.append(sample(seed,i,shift=mode=="shift",clean=mode=="clean"))
        plant.robot.cache_clear()
    bank={k:np.stack([v[k] for v in data]) for k in data[0]}
    save(out/"ident.npz",**bank)
    result(dict(n=end-start,seed=seed,mode=mode,starts=start,measurements=(end-start)*30,
        rank=bank["rank"].mean(0).tolist(),mass_error_g=(abs(bank["z"]-bank["teacher"])[:,:,0].mean(0)*200).tolist()))

def load_job(folder):
    with np.load(folder/"ident.npz")as d:return dict(d)

def load_set(mode,group="ident"):
    root=DIR/group
    ids=range(0,TRAIN_N if mode=="fit" else DEV_N,CHUNK)
    data=[load_job(verify(root/(mode+str(i))))for i in ids]
    return {k:np.concatenate([r[k]for r in data])for k in data[0]}

def plan():
    jobs={}
    for start in range(0,TRAIN_N,CHUNK):
        jobs[f"fit{start}"]=Task("mx_ident.py",("fit",FIT_ROOT,start,start+CHUNK),files=ID_FILES)
        if start<DEV_N:
            for mode in ("dev","shift","clean"):
                jobs[f"{mode}{start}"]=Task("mx_ident.py",(mode,DEV_ROOT,start,start+CHUNK))
    jobs["summary"]=Task("mx_ident.py",("summary",),tuple(jobs))
    return jobs

if __name__=="__main__":
    if sys.argv[1]=="summary":
        modes={}
        for key in json.loads(os.environ["MX_DEPS"]):
            a=json.loads((dep(key)/"result.json").read_text())
            modes[a["mode"]]=modes.get(a["mode"],0)+a["n"]
        assert modes==dict(fit=TRAIN_N,dev=DEV_N,shift=DEV_N,clean=DEV_N)
        result(modes)
    else:make(int(sys.argv[2]),int(sys.argv[3]),int(sys.argv[4]),sys.argv[1],Path(os.environ["MX_OUT"]))
