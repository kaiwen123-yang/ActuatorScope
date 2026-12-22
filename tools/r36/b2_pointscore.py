"""Task-first physical controls: strictly separate eight burden tests from tracking."""
from common import *
import b2_plant as b,b2_data as data,b2_points as est,b2_inverse as inv
import sys
from concurrent.futures import ProcessPoolExecutor
DIR=b.HOME/"point_values"
DIR.mkdir(exist_ok=True)
BURDEN=[1,2,3,4,6,7,8,9]
def select(x):
    # Batch, estimates, actions, measures
    d=x-x[:,:,:1,:]
    ok=(d[...,BURDEN]<=1.e-10).all(-1)
    check(ok[:,:,0].all(),"baseline")
    a=np.where(ok,x[...,0],np.inf).argmin(2)
    return np.where(np.take_along_axis(d[...,0],a[...,None],2)[:,:,0]<-1.e-7,a,0)
def stats(x,base):
    d=x-base
    return dict(mean=x.mean(0).tolist(),tracking_gain=float(-d[:,0].mean()),
                task_raises=int((d[:,1:5]>1.e-10).any(1).sum()),total_raises=int((d[:,6:10]>1.e-10).any(1).sum()),
                raises=int((d[:,BURDEN]>1.e-10).any(1).sum()),
                better=int((d[:,0]<-1.e-7).sum()),worse=int((d[:,0]>1.e-7).sum()),
                worst5=float(np.sort(x[:,0])[-int(np.ceil(.05*len(x))):].mean()))
def load(tag,i):
    f=data.data_path(tag,i);raw=data.readpath(f)
    size=len(b.FAMILY)
    take=lambda k:raw[k][:,::data.N].reshape(32*size,-1)
    d,c=take("d"),take("c")
    with np.load(est.path(tag,i)) as obj:
        np.testing.assert_array_equal(obj["sig"],[*est.sig(),sha(inv.path(tag,i)),sha(f)])
        z=obj["models"].astype(float)
    check(z.shape==(32*size,len(est.NAMES),16),"order")
    m=len(est.NAMES)
    _,_,q,_=b.run(d.repeat(m,0),z.reshape(-1,16),c.repeat(m,0),b.actions(raw["step"].repeat(size*m)))
    q=q.reshape(len(d),m,len(b.GRID),14)
    predicted=select(q)
    free=q[...,0].argmin(2)
    true=raw["y"][:,::data.N].reshape(len(d),len(b.GRID),14)
    price=true[np.arange(len(d))[:,None],predicted]
    upper=select(true[:,None])[:,0]
    return dict(predicted=predicted,free=free,truth=true,forecast=q,actual=price,upper=upper)
def run(tag):
    check(tag in ("pilot","dev","cal"),"development only")
    n=b.SPLITS[tag][1];b.function()
    with ProcessPoolExecutor(int(os.getenv("AS_WORKERS",16))) as pool:
        results=list(pool.map(load,[tag]*(n//32),range(0,n,32)))
    group={k:np.concatenate([r[k] for r in results]) for k in results[0]}
    groups={}
    for i,fam in enumerate(b.FAMILY):
        z={k:v[i::6] for k,v in group.items()}
        anchor=z["truth"][:,0]
        table={"base":stats(anchor,anchor),"oracle":stats(z["truth"][np.arange(n),z["upper"]],anchor)}
        for j,label in enumerate(est.NAMES):
            a=stats(z["actual"][:,j],anchor)
            pred=z["forecast"][:,j];y=z["truth"]
            a.update(changed=int((z["predicted"][:,j]!=0).sum()),
                mae=abs(pred-y).mean((0,1)).tolist(),effect_mae=abs(pred-pred[:,:1]-y+y[:,:1]).mean((0,1)).tolist())
            table[label]=a
        groups[fam]=table
    save(DIR/(tag+".npz"),sig=np.array([*est.sig(),sha(Path(__file__))]),**group)
    report("b2_points_"+tag,source=est.sig(),score=sha(Path(__file__)),fields=b.FIELDS,
           n=n,groups=groups,root=b.SPLITS[tag][0])
if __name__=="__main__":
    verify()
    for tag in sys.argv[1:]:run(tag)
