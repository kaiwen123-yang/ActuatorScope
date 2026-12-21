"""E9. Paired synthetic sensor challenges, fit split uses E2 and evaluations use fresh parents."""
from common import *
import observer as ob, plantdata as pd
from concurrent.futures import ProcessPoolExecutor

ROOT=RUN/"er/faults"
ROOT.mkdir(exist_ok=True,parents=True)
JOBS={"fit":(366101,12288),"nominal":(366301,4096),"load":(366302,4096)}
TAGS=("clean","single","burst")

def code():return np.array([sha(Path(k)) for k in (__file__,pd.__file__,ob.__file__)])

def history(p,hist):
    zero=np.zeros((len(p),2))
    val,_=ob.simulate(p,hist,zero,False)
    J=(ob.jac(val)/np.array([.001,.025])).transpose(0,2,3,1)
    return val[:,0],J

def corrupt(x,rng,tag):
    y=x.copy()
    if tag=="clean":return y
    n=len(y);k=3 if tag=="burst" else 1
    start=rng.integers(0,pd.H-k+1,n)
    chan=rng.integers(0,2,n)
    scale=np.where(chan==0,.001,.025)
    bias=rng.choice([-1,1],n)*scale*rng.uniform(8,28,n)
    if tag=="fit":bias*=rng.random(n)<.70
    for j in range(k):y[np.arange(n),start+j,chan]+=bias
    return y

def generate(job):
    tag,j=job
    f=ROOT/f"{tag}_{j:03d}.npz"
    if f.exists():
        check(np.array_equal(np.load(f)["sig"],code()),"generation code")
        return
    if tag=="fit":
        orig=pd.PATH/f"fit_{j:03d}.npz"
        with np.load(orig) as a:
            check(a["sig"][0]==sha(Path(pd.__file__)),"fit origin")
            data={k:a[k] for k in ("p","hist","plan","latent","obs","y")}
    else:
        pd.SPLITS[tag]=JOBS[tag]
        p,d,hist,plan,ext=pd.inputs(tag,j)
        measured,y,_=pd.reference(p,d,hist,plan,ext)
        obs=np.rint(measured/[.0005,.01])*[.0005,.01]
        data=dict(p=p,hist=hist,plan=plan,latent=d,obs=obs,y=y)
    nominal,J=history(data["p"],data["hist"])
    obs=data.pop("obs")
    for i,mode in enumerate(("fit",) if tag=="fit" else TAGS):
        a=corrupt(obs,np.random.default_rng([366399,JOBS[tag][0],j,i]),mode)
        data[mode]=a
        count=np.count_nonzero(a!=obs,axis=(1,2))
        if mode!="fit":check(np.all(count=={"burst":3,"single":1,"clean":0}[mode]),"fault support")
        else:data["affected"]=count
    save(f,**data,J=J,base=nominal,sig=code())

def run():
    verify()
    jobs=[(tag,i) for tag,(_,n) in JOBS.items() for i in range(n//pd.BLOCK)]
    with ProcessPoolExecutor(int(os.getenv("AS_WORKERS",14))) as ex:
        for k,_ in enumerate(ex.map(generate,jobs)):
            if (k+1)%32==0:print("ready",k+1,flush=True)
    for tag,(_,n) in JOBS.items():
        values={}
        for i in range(n//pd.BLOCK):
            with np.load(ROOT/f"{tag}_{i:03d}.npz") as a:
                check(np.array_equal(a["sig"],code()),"code")
                for k in a.files:
                    if k!="sig":values.setdefault(k,[]).append(a[k])
        data={k:np.concatenate(v) for k,v in values.items()}
        check(len(data["p"])==n,"parents")
        save(ROOT/f"{tag}.npz",**data,sig=code())
        print("assembled",tag,n,int(data.get("affected",np.zeros(1)).sum()),flush=True)
if __name__=="__main__":run()
