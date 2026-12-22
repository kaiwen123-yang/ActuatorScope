"""Point, analytical limit averaging and worst-limit comparisons on the passive menu."""
from common import *
import b2_limit as a,b2_pointscore as ps,b2_plant as b,b2_data as data
from concurrent.futures import ProcessPoolExecutor
import sys
def pick(x):
    mask=(x[:,:,1:9]<=1e-7).all(2)
    mask[:,0]=True
    return np.where(mask,x[:,:,0],np.inf).argmin(1)
def avg(v):
    return v.mean(0).tolist()
def read(tag,i):
    with np.load(a.path(tag,i)) as z:
        check(np.array_equal(z["sig"],np.array([*a.sig(),sha(a.aligned.path(tag,i)),sha(data.data_path(tag,i))])),"limit signature")
        return {k:z[k] for k in z if k!='sig'}
def main(tag):
    with ProcessPoolExecutor(10) as pool:
        rows=list(pool.map(read,[tag]*(b.SPLITS[tag][1]//32),range(0,b.SPLITS[tag][1],32)))
    z={k:np.concatenate([x[k]for x in rows]) for k in rows[0]}
    with np.load(ps.DIR/f"{tag}.npz") as src:
        truth=src["truth"][:,:,a.CHANNELS].copy()
        baseline=src["predicted"][:,-1]
    ix=np.arange(len(truth));base=truth[ix,baseline]
    check(np.array_equal(z['action'].shape,truth.shape),"shape")
    out={}
    y=z['action'];corrected=y+z['effect'];mean=corrected-corrected[:,:1]
    deltas=dict(point=y-y[:,:1],wide=mean,low=z['first']-z['first'][:,:1],high=z['last']-z['last'][:,:1],
                worst=z['envelope'].copy())
    deltas["worst"][:,:,0]=mean[:,:,0]
    for name,q in deltas.items():
        k=pick(q)
        y=truth[ix,k]
        d=y-base
        r=(y-truth[:,0])[:,1:9]
        e=q-(truth-truth[:,:1])
        out[name]=dict(actual=avg(y),delta=avg(d),mae=avg(abs(e).mean(1)),
          rms=avg(np.sqrt((e**2).mean(1))),changed=int((k!=baseline).sum()),risk=float((r>1e-10).any(-1).mean()),
          relative_risk=float((d[:,1:9]>1e-10).any(-1).mean()),by_family=[avg(d[i::6]) for i in range(6)])
    info={name:float(z['active'][i::6].mean()) for i,name in enumerate(b.FAMILY)}
    report("b2_cap_"+tag,scores=out,equivalent=info,max_err=float(z['err'].max()),
           parents=b.SPLITS[tag][1],all_n=len(base),active=int(z["active"].sum()),source=a.sig(),code=sha(Path(__file__)))
    print(tag,[(k,q['actual'][0],q['risk'],q["changed"]) for k,q in out.items()])
if __name__=="__main__":
    verify()
    for tag in sys.argv[1:]:main(tag)
