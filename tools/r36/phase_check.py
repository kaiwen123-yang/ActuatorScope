"""New parents and finer release times. Preserve E20D choices before scoring, stress a denser veto separately."""
from common import *
import onset_data as od, onset as o, uncertain_fit as uf, uncertain_score as metrics, amplitude as ac
import latemove as fb, coupled as c, fresh, reliability, plantdata as pd, synthetic
import torch as t
from scipy.linalg import expm
from concurrent.futures import ProcessPoolExecutor
import sys
ROOT=od.ROOT/"phase_v2"
ROOT.mkdir(exist_ok=True)
SEED=367008
N=4096

def sig():return np.array([sha(Path(__file__)),*ac.sig()])

def generate(j):
    # Local process only. Use the existing timing split generator with a disjoint root and path.
    od.ROOT=ROOT
    od.SETS={"timing":SEED}
    od.shard(("timing",j))
    dest=ROOT/f"teacher_{j:03d}.npz"
    code=np.array([sha(Path(__file__)),*od.sig()])
    if dest.exists():
        check(np.array_equal(np.load(dest)["sig"],code),"stale teacher");return
    with np.load(ROOT/f"timing_{j:03d}.npz") as a:
        p,d,h,plan=a["p"],a["latent"],a["hist"],a["plan"]
        force=a["force"];start=a["onset"]
        pd.SPLITS["load"]=(SEED,N)
        np.testing.assert_array_equal(p,pd.inputs("load",j)[0])
        actual=p.copy();actual[:,[7,3]]*=1+d
        def system(row):
            A=np.zeros((7,7));A[:6,:6]=synthetic.matrix(*row);A[3,6]=1/row[1]
            return expm(pd.STEP*A)[:5]
        P=np.stack([system(v) for v in actual])
        _,_,cut=pd.reference(p,d,h,plan[:,[0,8,16]],np.zeros((len(p),20)))
        x=np.zeros((len(p),3,5));x[:,0]=cut
        traces=[]
        for k in range(80):
            cmd=np.stack([plan[:,8,k//4],np.full(len(x),float(16<=k<24)),np.zeros(len(x))],1)
            x=np.einsum("nij,nkj->nki",P[:,:,:5],x)+cmd[:,:,None]*P[:,None,:,5]
            x[:,2]+=P[:,:,6]
            tau=actual[:,2,None]*(x[...,0]-x[...,2])+actual[:,3,None]*(x[...,1]-x[...,3])
            traces.append(np.stack([x[...,2],x[...,4],tau],2))
        z=np.stack(traces,2)
        step=np.pad(z[:,2],((0,0),(1,0),(0,0)))
        ts=np.arange(1,81)
        first=step[np.arange(len(x))[:,None],(ts[None]-4*start[:,None]).clip(min=0)]
        y0=z[:,0,None]+z[:,1,None]*od.ud.ACTIONS[None,:,None,None]
        ref=plan[:,8:9].repeat(4,2)
        ys=[]
        for end in range(16,61):
            shift=first-step[:,(ts-end).clip(min=0)]
            y=y0+force[:,None,None,None]*shift[:,None]
            peak=abs(y[...,1:]).max(2)
            cost=1000*np.sqrt(((y[...,0]-ref)**2).mean(2))+2*peak.sum(2)
            ys.append(np.concatenate([cost[...,None],peak],2))
        truth=np.stack(ys,1)
        np.testing.assert_allclose(truth[:,::4],a["truth"],atol=1e-9)
        save(dest,truth=truth,sig=code)

def refine(a,res,candidates):
    # Keep the original selections. An additional diagnostic rejects the chosen action if any
    # intermediate release tick has a peak-increase witness. This never sees evaluation labels.
    results={}
    for method,dec in candidates.items():
        old,pick=dec[:,0],dec[:,2]
        rejected=t.zeros_like(old,dtype=t.bool)
        for j in range(4):
            keep=res["valid"][:,j]&(old!=pick)
            if not keep.any():continue
            r=t.where(keep)[0]
            for idx in r.split(24):
                p,h,plan=[a[k][idx] for k in ("p","hist","plan")]
                corner=p.new_tensor([[0,0],[-1,-1],[-1,1],[1,-1],[1,1]])
                d=res["center"][idx,None,1:]+res["radius"][idx,None,1:]*corner
                d=d.clamp(-p.new_tensor([.45,.8]),p.new_tensor([.45,.8]))
                z,_,step=fb.paths(p.repeat_interleave(5,0),d.flatten(0,1),h.repeat_interleave(5,0),plan.repeat_interleave(5,0))
                n=len(idx);z=z.view(n,5,17,80,3)
                ix=t.arange(n,device=p.device)
                ts=t.arange(1,81,device=p.device)
                end=t.arange(16,61,device=p.device)
                end=end[end%4!=0];k=len(end)
                unit=step[:,None,(ts-4*j).clamp_min(0)]-step[:,(ts[None,:]-end[:,None]).clamp_min(0)]
                # step includes drive angle and is ordered [a,I,q,tau]. z is [q,I,tau].
                unit=unit[...,[2,1,3]]
                verified=t.zeros(n,device=p.device,dtype=t.bool)
                for col in (1,2):
                    def trace(ids):
                        return z[ix,:,ids[idx],:,col][:,:,None,:].expand(-1,-1,k,-1).reshape(-1,80)
                    bad=ac.possible(trace(old),trace(pick),unit[...,col].reshape(-1,80),
                        res["low"][idx,j].repeat_interleave(5*k),res["high"][idx,j].repeat_interleave(5*k))
                    verified|=bad.view(n,-1).any(1)
                rejected[idx]|=verified
        results[method]=t.cat([dec,t.where(rejected,old,pick)[:,None]],1)
    return results

@t.inference_mode()
def run(s):
    c.setup(s);check(s in SEEDS,"seed")
    code=sig()
    nets={k:fresh.load_net(k,s,reliability.signature()) for k in ("ordinary","weighted","weighted_random")}
    coef=t.tensor(np.load(uf.ROOT/f"error_{s}.npz")["calibration"],device="cuda")
    rows={}
    for j in range(N//pd.BLOCK):
        dest=ROOT/f"picks_{s}_{j}.npz"
        if dest.exists():
            check(np.array_equal(np.load(dest)["sig"],code),"picks");continue
        with np.load(ROOT/f"timing_{j:03d}.npz") as src:
            check(np.array_equal(src["sig"],od.sig()),"prefix")
            # Only the prefix, known parameters and future candidates.
            a={k:t.tensor(src[k],device="cuda") for k in uf.KEYS}
        est=uf.estimate(a,nets)
        inputs=[a[k] for k in ("p","hist","plan")]
        res=o.decide(*inputs,a["feed"],est,coef,True)
        picks=ac.batch(*inputs,res)
        out=refine(a,res,picks)
        save(dest,sig=code,**{k:v.cpu().numpy() for k,v in out.items()})
        if (j+1)%8==0:print("done",s,j+1,t.cuda.max_memory_allocated()//2**20,flush=True)

def score():
    signature=sig()
    labels=[]
    for j in range(N//pd.BLOCK):
        with np.load(ROOT/f"teacher_{j:03d}.npz") as f:
            check(np.array_equal(f["sig"],[sha(Path(__file__)),*od.sig()]),"teacher")
            labels.append(f["truth"])
    truth=np.concatenate(labels)
    result={}
    for ref in ("coarse","wide"):
        decisions=[]
        for s in SEEDS:
            parts=[]
            for j in range(N//pd.BLOCK):
                with np.load(ROOT/f"picks_{s}_{j}.npz") as f:
                    check(np.array_equal(f["sig"],signature),"signature")
                    parts.append(f[ref])
            decisions.append(np.concatenate(parts))
        ids=np.stack(decisions)
        groups={}
        for k,y in (("original_grid",truth[:,::4]),("fine_truth",truth)):
            rows={}
            for i,method in ((0,"baseline"),(1,"sampled"),(2,"continuous"),(5,"extra_veto")):
                values=np.stack([metrics.metrics(y,row[:,i],row[:,0]) for row in ids])
                info=metrics.summary(values,ids[:,:,i],ids[:,:,0])
                flags=values[:,:,6].any(0)
                info.update(cost_up=int(values[:,:,3].any(0).sum()),peak_ids=np.where(flags)[0].tolist()[:20],
                            bigger_step=float((np.abs(ids[:,:,i]-ids[:,:,0])>=2).mean()))
                rows[method]=info
            groups[k]=rows
        result[ref]=groups
    report("e20e",results=result,parents=N,seeds=SEEDS,seed=SEED,columns=metrics.LABELS)

if __name__=="__main__":
    verify()
    if sys.argv[1]=="make":
        with ProcessPoolExecutor(int(os.environ.get("AS_WORKERS",14))) as pool:
            for j,_ in enumerate(pool.map(generate,range(N//pd.BLOCK))):
                if (j+1)%8==0:print("CPU",j+1,flush=True)
    elif sys.argv[1]=="score":score()
    else:run(int(sys.argv[1]))
