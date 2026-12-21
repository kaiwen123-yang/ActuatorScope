"""D7: robustness to bank membership and empirical calibration across disjoint simulator parents."""
from common import *
import support as b
import sys
from concurrent.futures import ProcessPoolExecutor

def prepare(tag):
    import worlds as w
    import torch as t
    files=[]
    for j in range(0,b.SIZE,32):
        with np.load(b.DIR/f"{tag}_{j:04d}.npz") as d:
            check(d["code"].item()==sha(Path(b.__file__)),"cache")
            files.append([d[k] for k in ("x","r","y","ll","v")])
    x,plan,y,lp,v=[np.concatenate(c) for c in zip(*files)]
    P,theta=w.param_bank(128)
    vals=[];log=[]
    for it in range(0,b.SIZE,256):
        sl=slice(it,it+256)
        cut,u,p,er,_=w.encode(w.gpu(x[sl]),P,theta)
        vals.append(w.outcomes(cut,u,w.gpu(plan[sl]).T,P,theta).cpu().numpy())
        log.append((-.65*t.log1p(er.square().sum(-1))).sum(1).cpu().numpy())
    full=np.concatenate([np.vstack(vals),v],1)
    ll=np.column_stack([np.vstack(log),lp])
    save(b.DIR/f"paired_{tag}.npz",y=y,values=full,ll=ll,code=np.array(sha(Path(__file__))))

def assess(job):
    tag,seed=job
    with np.load(b.DIR/f"paired_{tag}.npz") as d:
        check(d["code"].item()==sha(Path(__file__)),"version")
        y,v,ll=[d[k] for k in ("y","values","ll")]
    rng=np.random.default_rng(362102+seed)
    sel=np.r_[rng.choice(128,64,replace=False),128+rng.choice(128,64,replace=False)]
    cost=lambda y:y[...,0]+2*y[...,1]+2*y[...,2]
    truth=cost(y)
    results=[]
    for temp in (.25,.5,1.,2.):
        log=ll[:,sel]*temp
        wt=np.exp(log-log.max(1,keepdims=True));wt/=wt.sum(1,keepdims=True)
        h=v[:,sel];mean=np.einsum("ij,ijak->iak",wt,h)
        price=cost(mean);pick=price.argmin(1);ix=np.arange(len(h))
        reg=truth[ix,pick]-truth.min(1)
        torque=h[ix,:,pick,2];avg=mean[ix,pick,2];cnt=y[ix,pick,2]
        order=np.argsort(torque,axis=1)
        cum=np.take_along_axis(wt,order,1).cumsum(1)
        q95=torque[ix,order[ix,(cum>=.95).argmax(1)]]
        results.append(np.stack([reg,(cnt-avg>.1).astype(float),((y[:,:,2]-h[...,2].max(1))>.1).all(1),
                cnt-q95,abs(cnt-avg),1./np.square(wt).sum(1),np.maximum(0,cnt-avg)],1))
    return np.stack(results)

def run():
    sizes=range(32);tags=("standard","offset");tables={}
    with ProcessPoolExecutor(int(os.getenv("AS_WORKERS",12))) as pool:
        for tag in tags:
            z=np.stack(list(pool.map(assess,[(tag,s) for s in sizes])))
            check(z.shape==(32,4,2048,7) and np.isfinite(z).all(),"eval")
            if tag=="standard":
                # Only 50% of base parents. Both split sides retain all four task indices.
                cal=np.arange(2048)%8<4
                buffer=np.quantile(z[:,:,cal,3],.95,axis=2,method="higher").clip(min=0)
                hold=~cal
            else:hold=np.ones(2048,dtype=bool)
            tab={}
            for j,temp in enumerate((.25,.5,1.,2.)):
                a=z[:,j,hold];v=a.mean(1)
                reg=v[:,0]
                tableall=z[:,j].mean(1)
                tab[str(temp)]=dict(regret_on_all_min_med_max=np.quantile(tableall[:,0],[0,.5,1]).tolist(),
                    n_eval=int(hold.sum()),regret_mean=float(reg.mean()),under=float(v[:,1].mean()),
                    unavoidable=float(v[:,2].mean()),coverage_raw=float(np.mean(a[:,:,3]<=0)),
                    coverage_cal=float(np.mean(a[:,:,3]<=buffer[:,j,None])),avg_margin_Nm=float(buffer[:,j].mean()),
                    ess=float(v[:,5].mean()),shaft_mae=float(v[:,4].mean()),
                    mean_positive_under_Nm=float(v[:,6].mean()))
            tables[tag]=tab;save(b.DIR/f"random_{tag}.npz",stats=z)
            print("OK",tag,flush=True)
    report("d7",groups=tables,subsets=32,unique_parents=4096)
if __name__=="__main__":
    verify()
    if sys.argv[1]=="make":
        for tag in ["standard","offset"]:prepare(tag)
    else:run()
