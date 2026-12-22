"""ABC1. Score common controllers. Teacher cost reads occur after the two action selections."""
from common import *
import abc_plant as p,abc_info as inf
import subprocess,ctypes as ct,sys
from scipy.special import softmax,logsumexp
from concurrent.futures import ProcessPoolExecutor
MODES=("plain","gate","signed","effect","cross","joint","reverse","random")
PHYS=("normal","robust")
PRED=p.BASE/"pred"
SCORE=p.BASE/"score"
SCORE.mkdir(exist_ok=True)
GRID=(.65,.8,1.,1.25,1.6,2.)
def temp(tag):
    import abc_predict as pp
    check(tag=="cal","calibration fold")
    paths=[pp.path(tag,s) for s in SEEDS]
    labels=[]
    for j in range(len(p.blocks(tag))):
        z=inf.read(tag,j)
        labels.append(inf.observe(z,p.ROOTS[tag][0],j,"clean")[0])
    truth=np.concatenate(labels)
    table={}
    for seed,f in zip(SEEDS,paths):
        with np.load(f) as a:
            check(np.array_equal(a['sig'],pp.sig(tag,seed)),"calibration signature")
            for mode in MODES:
                logits=np.concatenate([a[mode+"_"+k] for k in inf.CHANNELS]).astype(float)
                y=np.tile(truth,len(inf.CHANNELS))
                vals=[float((logsumexp(logits/t,axis=1)-logits[np.arange(len(y)),y]/t).mean()) for t in GRID]
                table[f"{mode}_{seed}"]={"loss":vals,"T":GRID[np.argmin(vals)]}
    write(SCORE/"temperature.json",dict(source=sha(Path(__file__)),grid=GRID,rows=table))
    print("calibrated",[(k,x["T"])for k,x in table.items()])

# Same integrator, one parameter vector per parent rather than a padded 32-entry bank.
ONE=p.SRC.replace('cmd+(j/32)*46','cmd+j*46')
FAST=p.BASE/("one_"+hashlib.sha256(ONE.encode()).hexdigest()[:12]+".so")
def build():
    if not FAST.exists():
        out=FAST.with_suffix(f".{os.getpid()}.part")
        subprocess.run(["g++","-O3","-ffp-contract=off","-std=c++17","-shared","-fPIC","-x","c++","-","-o",str(out)],input=ONE,text=True,check=True)
        out.replace(FAST)
def single(z,weight):
    par=(weight[...,None]*z['p']).sum(1)
    par[:,12]=np.rint(par[:,12])
    n=len(par)
    args=[np.ascontiguousarray(x,dtype=np.float64) for x in (par,z['command'])]
    buf=[np.zeros((n,*s)) for s in [(24,2),(7,),(3,4,2),(9,2,5)]]
    func=ct.CDLL(str(FAST)).simulate
    func.restype=None
    func.argtypes=[ct.c_int,ct.c_int]+[ct.c_void_p]*6
    func(n,2,*[a.ctypes.data for a in args+buf])
    return inf.price(buf[-1]).mean(-1)

def simulate_weights(tag,j,z,logits,cal):
    result={}
    n=len(z["task"]);ix=np.arange(n)
    low=inf.price(z["lowy"]).mean(-1)
    names=PHYS+tuple(m+"_"+str(seed) for m in MODES for seed in SEEDS)
    for ch in inf.CHANNELS:
        true,y,new,std=inf.observe(z,p.ROOTS[tag][0],j,ch)
        gauss=inf.loglike(z["lowh"],y,std).sum((-1,-2))
        robust=(-2*np.log1p(((z["lowh"]-y[:,None])/std)**2/3)).sum((-1,-2))
        logp={"normal":gauss,"robust":robust}
        for k in names[2:]:logp[k]=logits[ch+"_"+k]/cal[k]["T"]
        methods={}
        # Observe only the branch selected by this observer at t=0.
        for k in names:
            w=softmax(logp[k],axis=1)
            c=inf.costs(w,low);idx=c.argmin(1)
            ent=-(w*np.log(w.clip(1e-300))).sum(1)
            second=inf.rolling(w,low,new,z["lowpost"],std,ch)
            check(np.array_equal(second//3,idx//3),"prefix")
            methods[k]=(idx,second,c,w,ent)
            if k in PHYS or k.startswith("joint_"):
                mode=low[ix,w.argmax(1)]
                mean=single(z,w)
                methods["MAP_"+k]=(mode.argmin(1),mode.argmin(1),mode,w,ent)
                methods["mean_"+k]=(mean.argmin(1),mean.argmin(1),mean,w,ent)
        raw=z["refy"][ix,true]
        truth=inf.price(raw).mean(-1)
        best=truth.min(1)
        rows={}
        for k,(a,b,c,w,h) in methods.items():
            value=inf.picked(truth,a)
            live=inf.picked(truth,b)
            eff=((c-c[:,4:5])-(truth-truth[:,4:5]))
            q=raw[ix,a].mean(1)
            rows[k]=np.stack([value,live,value-best,live-best,a,b,
                 np.sqrt((eff**2).sum(1)/8), -np.log(w[ix,true].clip(1e-250)),h,
                 q[:,0],q[:,1],q[:,2],q[:,3],(a!=b).astype(float)],1)
        for k,q in rows.items():
            check(np.isfinite(q).all(),"output")
            result[ch+"_"+k]=q
        result[ch+"_oracle"]=best
    return result

def block(j):
    return simulate_weights(TAG,j,inf.read(TAG,j),{k:v[j*p.BS:(j+1)*p.BS] for k,v in LOGITS.items()},CAL)
def run(tag):
    global CAL,LOGITS,TAG
    TAG=tag
    table=json.loads((SCORE/"temperature.json").read_text())
    check(table["source"]==sha(Path(__file__)),"cal code")
    CAL=table["rows"];LOGITS={}
    for seed in SEEDS:
        file=PRED/f"{tag}_{seed}.npz"
        with np.load(file) as a:
            for ch in inf.CHANNELS:
                for m in MODES:LOGITS[f"{ch}_{m}_{seed}"]=a[m+"_"+ch].astype(float)
    with ProcessPoolExecutor(int(os.getenv("AS_WORKERS",18))) as pool:
        rows=list(pool.map(block,range(len(p.blocks(tag)))))
    save(SCORE/(tag+".npz"),sig=sha(Path(__file__)),**{k:np.concatenate([v[k] for v in rows]) for k in rows[0]})
    print("evaluated",tag,flush=True)

def verify_inputs(tag):
    import abc_predict as pp
    for s in SEEDS:
        with np.load(pp.path(tag,s)) as a:check(np.array_equal(a["sig"],pp.sig(tag,s)),"weights or inputs changed")
    z=inf.read(tag,0)
    pick=np.arange(len(z["task"]))%32
    np.testing.assert_allclose(single(z,np.eye(32)[pick]),inf.price(z['lowy'][np.arange(len(pick)),pick]).mean(-1),rtol=5.e-7)
    print("single and batched agree",tag)
if __name__=="__main__":
    verify()
    if sys.argv[1]=="calibrate":temp("cal")
    elif sys.argv[1]=="verify":
        build()
        for tag in sys.argv[2:]:verify_inputs(tag)
    else:
        build()
        for tag in sys.argv[1:]:run(tag)
