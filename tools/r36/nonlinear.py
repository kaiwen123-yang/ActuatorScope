"""E9 supplemental CPU audit. Cauchy reweighting plus three nonlinear iterations; independent SciPy scoring."""
from common import *
from concurrent.futures import ProcessPoolExecutor
import plantdata as pd, observer as ob, faults as f
import sys

ROOT=RUN/"er/nls"
ROOT.mkdir(exist_ok=True,parents=True)

def identify(p,hist,observed,robust):
    x=np.zeros((len(p),2))
    scale=np.array([.001,.025])
    for j in range(3):
        y,_=ob.simulate(p,hist,x,False)
        J=(ob.jac(y)/scale).transpose(0,2,3,1)
        e=(observed-y[:,0])/scale
        weight=1/(1+(e/1.5)**2) if robust else np.ones_like(e)
        gram=np.einsum("ntej,ntek,nte->njk",J,J,weight)
        rhs=np.einsum("ntej,nte,nte->nj",J,e,weight)
        x=(x+np.linalg.solve(gram+4*np.eye(2),rhs[:,:,None])[:,:,0]).clip(-ob.BOUND,ob.BOUND)
    return x

def score(y,plan):
    track=1000*np.sqrt(np.mean((y[...,0]-plan[:,:1].repeat(4,2))**2,axis=2))
    peaks=np.abs(y[...,1:]).max(2)
    return track+2*peaks.sum(-1),peaks

def worker(job):
    tag,j=job
    source=f.ROOT/f"{tag}_{j:03d}.npz"
    file=ROOT/source.name
    sig=np.array([sha(Path(__file__)),sha(source),sha(Path(ob.__file__)),sha(Path(pd.__file__))])
    if file.exists():
        check(np.array_equal(np.load(file)["sig"],sig),"stale CPU baseline")
        return
    with np.load(source) as a:
        check(np.array_equal(a["sig"],f.code()),"inputs")
        p,hist,plan=[a[k] for k in ("p","hist","plan")]
        cost,peaks=score(a["y"],plan)
        ix=np.arange(len(p));rows={}
        for mode in f.TAGS:
            for robust in (False,True):
                d=identify(p,hist,a[mode],robust)
                traces=pd.reference(p,d,hist,plan,np.zeros((len(p),pd.FUTURE)))[1]
                estimated,pred=score(traces,plan)
                pick=estimated.argmin(1)
                regret=cost[ix,pick]-cost.min(1)
                diff=lambda t:t[:,1:]-t[:,:1]
                under=peaks[ix,pick,1]-pred[ix,pick,1]
                row=np.stack([regret,np.abs(diff(estimated)-diff(cost)).mean(1),np.maximum(0,under),under>.1],1)
                check(np.isfinite(row).all(),"scores")
                rows[mode+("_cauchy" if robust else "_gn")]=row
        save(file,sig=sig,**rows)

def results():
    import coupled as c
    output={}
    for tag in ("nominal","load"):
        files=[np.load(ROOT/f"{tag}_{i:03d}.npz") for i in range(f.JOBS[tag][1]//pd.BLOCK)]
        for mode in f.TAGS:
            sample=tag+"_"+mode
            vectors={}
            for method in ("gn","cauchy"):
                scores=np.concatenate([z[mode+"_"+method] for z in files])
                vectors[method]=np.repeat(scores[None],3,0)
            for variant in ("weighted","ordinary","random","weighted_random","only","reverse"):
                scores=[]
                for s in SEEDS:
                    path=RUN/"er/gates"/f"{variant}_{s}.npz"
                    check(sha(path)==json.loads(path.with_suffix(".json").read_text())["rows"],"model score")
                    scores.append(np.load(path)[sample][:,:4])
                vectors[variant]=np.stack(scores)
            output[sample]=dict(scores={k:c.m.summarize(v) for k,v in vectors.items()},
              vs_weighted={k:c.compare(vectors["weighted"],v) for k,v in vectors.items() if k in ("gn","cauchy")})
    report("e9robust",results=output,columns=["regret","effect_mae","under_Nm","miss_gt_0p1Nm"])
if __name__=="__main__":
    verify()
    if sys.argv[1]=="score":results()
    else:
        with ProcessPoolExecutor(int(os.getenv("AS_WORKERS",12))) as pool:
            for j,_ in enumerate(pool.map(worker,[(tag,k) for k in range(32) for tag in ("nominal","load")])):
                if (j+1)%16==0:print("CPU",j+1,flush=True)
