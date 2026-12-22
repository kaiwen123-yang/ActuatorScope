"""Within-support information decomposition for known independent finite bits."""
from common import *
import abc_plant as p, abc_info as inf,abc_score as score
from concurrent.futures import ProcessPoolExecutor
import math,sys
LABELS=["inertia_limit","delay_filter","friction_force","preload_transmission","gain_damping"]
ACTIONS=[np.arange(9),np.array([1,4,7]),np.array([0,8])]
def values(prob,cost):
    # Given one observation, sum the minima of unnormalized costs within each revealed class.
    n=len(prob)
    y=prob[...,None]*cost
    values=[]
    for bits in range(32):
        order=np.argsort(np.arange(32)&bits)
        cases=2**bits.bit_count()
        values.append(y[:,order].reshape(n,cases,-1,y.shape[-1]).sum(2).min(2).sum(1))
    v=np.stack(values,1)
    marginal=[];shares=[]
    for i in range(5):
        b=2**i
        ix=np.array([j for j in range(32) if not (j&b)])
        delta=v[:,ix]-v[:,ix+b]
        check(delta.min()>-1e-8,"extra information cannot hurt")
        credit=np.array([1/(5*math.comb(4,int(k).bit_count()))for k in ix])
        shares.append(delta@credit)
        marginal.append(delta[:,0])
    total=v[:,0]-v[:,-1]
    np.testing.assert_allclose(np.sum(shares,0),total,atol=1e-9)
    return np.stack([total,*marginal,*shares],1)
def block(job):
    tag,idx=job
    z=inf.read(tag,idx)
    costs=inf.price(z["refy"]).mean(-1)
    rows=[]
    for ch in ("clean","coarse"):
        _,y,_,sig=inf.observe(z,p.ROOTS[tag][0],idx,ch)
        q=inf.loglike(z["refh"],y,sig)
        weights=[inf.softmax(x,axis=1) for x in (q.sum((-1,-2)),q[:,:,-8:].sum((-1,-2)),q[:,:,:,0].sum(-1))]
        rows.append(np.stack([values(w,costs[:,:,a]) for a in ACTIONS for w in weights],1))
    return np.stack(rows,1)
def main(tag):
    n=p.ROOTS[tag][1]
    with ProcessPoolExecutor(int(os.getenv('AS_WORKERS',18))) as pool:
        x=np.concatenate(list(pool.map(block,[(tag,i) for i in range(n//p.BS)])))
    w=score.draws(n)
    out={}
    for j,ch in enumerate(("clean","coarse")):
        rows={}
        for h,menu in enumerate(("all9","first3","extreme2")):
            for u,obs in enumerate(("full","short","angle")):
                y=x[:,j,h*3+u]
                if tag=='info' and h==0 and u==0:
                    np.testing.assert_allclose(y[:,0],np.load(p.BASE/'info_info.npz')[ch+'_EVPI'],atol=1e-8)
                v=y.mean(0)
                ci=np.quantile(w@y,[.025,.975],axis=0)
                key=menu+"_"+obs
                rows[key]=dict(total=float(v[0]),total_ci=ci[:,0].tolist(),positive=int((y[:,0]>1.e-7).sum()),
                       marginal=v[1:6].tolist(),shapley=v[6:].tolist(),shapley_ci=ci[:,6:].T.tolist(),
                       families=[y[i::4].mean(0).tolist() for i in range(4)])
        out[ch]=rows
    save(p.BASE/f"value_{tag}.npz",rows=x)
    report("abc_value_"+tag,labels=LABELS,parents=n,root=p.ROOTS[tag][0],summary=out,
         source=sha(Path(__file__)),plant=p.identity())
if __name__=="__main__":
    verify()
    for tag in ("info","fresh"):main(tag)
