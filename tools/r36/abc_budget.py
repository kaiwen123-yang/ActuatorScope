"""Compare the same prior under changes to support and finite future-rollout budgets."""
from common import *
import abc_plant as p,abc_info as inf,abc_evaluate as ev,abc_support as a
from scipy.special import softmax
from concurrent.futures import ProcessPoolExecutor
import sys

K=(8,16,32)
DRAWS=16
VIEW=("clean","coarse","burst")
DIR=a.ROOT/"proposals"
def draw(mass,proposal,cost,truth,uniform):
    # Streaming inverse CDF. Common uniform random numbers across proposals, budgets nested.
    n=len(mass)
    cdf=np.cumsum(proposal,axis=1)
    cdf[:,-1]=1.
    js=np.stack([np.searchsorted(d,u,'right') for d,u in zip(cdf,uniform)])
    ix=np.arange(n)[:,None,None]
    w=mass[ix,js]/proposal[ix,js]
    check((w>0).all() and np.isfinite(w).all(),"support")
    vals=cost[ix,js]
    rows=[]
    for k in K:
        wk=w[:,:,:k];wk=wk/wk.sum(-1,keepdims=True)
        pred=(wk[...,None]*vals[:,:,:k,:]).sum(2)
        act=pred.argmin(-1)
        y=truth[np.arange(n)[:,None],act]
        delta=pred-(mass[:,:,None]*cost).sum(1)[:,None]
        err=np.sqrt(((delta-delta[:,:,4:5])**2).sum(2)/8)
        rows.append(np.stack([y,err,1/(wk**2).sum(-1)],2).mean(1))
    return np.stack(rows,1)
def worker(i):
    tag=TAG
    f=a.files(tag)[i]
    with np.load(f) as data:z={k:data[k]for k in ('par','cmd','out','bank','future','h','seed')}
    with np.load(DIR/f.name) as d:
        check(d['sig'][0]==sha(f) and np.array_equal(d['sig'][1:],STAMP),"inputs")
        props=d["proposals"].astype(float)
    full=a.library(z["par"]).reshape(a.BS,864,16)
    low=inf.price(z["future"].astype(float)).mean(-1)
    truth=inf.price(z["out"]).mean(-1)
    base=slice(a.CENTER*32,(a.CENTER+1)*32)
    rng=np.random.default_rng([int(z["seed"]),i,449])
    uniform=rng.uniform(size=(a.BS,DRAWS,max(K)))
    allrows=[]
    for j,ch in enumerate(VIEW):
        ys,std=sensor(z,i,ch)
        group=[]
        for v in range(2):
            y=truth[:,v];oracle=y.min(1)
            ps=props[:,j,v]
            ps/=ps.sum(-1,keepdims=True)
            obs=ys[:,v]
            r=(z["bank"].astype(float)-obs[:,None])/std
            loglike=(-2*np.log1p(r*r/3)).sum((-1,-2))
            mass=softmax(loglike,1)
            np.testing.assert_allclose(mass,ps[:,0],atol=2.e-5)
            results=[oracle]
            for mask in [base,slice(None)]:
                w=softmax(loglike[:,mask],1)
                c=low[:,mask]
                best=(w[:,:,None]*c).sum(1).argmin(1)
                point=c[np.arange(len(w)),w.argmax(1)].argmin(1)
                mean=ev.single(dict(p=full[:,mask],command=z["cmd"]),w).argmin(1)
                results.extend([inf.picked(y,best),inf.picked(y,point),inf.picked(y,mean)])
            slots=np.stack([draw(ps[:,0],ps[:,j],low,y,uniform) for j in range(5)],1)
            signals=np.stack([slots[:,0],slots[:,1],slots[:,2:].mean(1)],1)
            group.append(np.column_stack([*results,signals.reshape(len(y),-1)]))
        allrows.append(np.stack(group,1))
    return np.stack(allrows,1)

def aggregate(tag,u):
    import abc_score as s
    n=len(u);w=s.draws(n)
    check(u.shape==(n,3,2,34) and np.isfinite(u).all(),"size")
    check((u[:,:,:,1:7]>=u[:,:,:,0:1]-1e-7).all(),"oracle")
    table={};keys=("small","map32","mean32","wide","map864","mean864")
    for j,ch in enumerate((*VIEW,"balanced")):
        arr=u[:,j] if j<3 else u.mean(1)
        views={}
        interaction=(arr[:,1,1]-arr[:,1,4])-(arr[:,0,1]-arr[:,0,4])
        def stats(x):
            return [float(x.mean()),*np.quantile(w@x,[.025,.975]).tolist(),int((x>1.e-7).sum()),int((x< -1.e-7).sum())]
        for v,label in enumerate(("original","continuous")):
            z=arr[:,v];oracle=z[:,0]
            y={m:z[:,i+1]-oracle for i,m in enumerate(keys)}
            means={m:float(x.mean())for m,x in y.items()}
            tail={m:float(np.sort(x)[-int(np.ceil(.05*n)):].mean())for m,x in y.items()}
            contrast={m+"-wide":stats(y[m]-y["wide"]) for m in keys if m!="wide"}
            sel=z[:,7:].reshape(n,3,3,3)
            summary={}
            for t,k in enumerate(K):
                methods={}
                for q,m in enumerate(("history","virtual","learned")):
                    data=sel[:,q,t]
                    methods[m]=dict(regret=float((data[:,0]-oracle).mean()),rms=float(data[:,1].mean()),
                        ess=float(data[:,2].mean()),control_gain=stats(sel[:,0,t,0]-data[:,0]),
                        rms_gain=stats(sel[:,0,t,1]-data[:,1]))
                summary[k]=methods
            views[label]=dict(mean=means,worst5=tail,contrast=contrast,budget=summary)
        table[ch]=dict(views=views,interaction=stats(interaction))
    report("abc_lattice_"+tag,group=a.GROUPS[tag][0],n=n,repeats=DRAWS,table=table,
           source=sha(Path(__file__)),stamp=STAMP.tolist())
def main(tag):
    global TAG,STAMP,sensor
    TAG=tag
    with np.load(DIR/a.files(tag)[0].name) as f:STAMP=f["sig"][1:]
    with ProcessPoolExecutor(int(os.getenv('AS_WORKERS',18))) as pool:
        u=np.concatenate(list(pool.map(worker,range(len(a.files(tag))))))
    save(a.ROOT/(tag+"_contrast.npz"),x=u,stamp=STAMP)
    aggregate(tag,u)
if __name__=="__main__":
    from abc_allocation import sensor,lineage,path
    verify();ev.build()
    for tag in sys.argv[1:]:
        with np.load(DIR/a.files(tag)[0].name) as f:
            check(np.array_equal(f["sig"][1:],np.array([*lineage(),*[sha(path(seed))for seed in SEEDS]])),"frozen")
        main(tag)
