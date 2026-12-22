"""Post-hoc oracle. One command changed, frozen successful or unsuccessful suffix replayed unchanged."""
from common import *
import b2_plant as b,b2_data as data,b2_recede as r
import sys
from concurrent.futures import ProcessPoolExecutor
DIR=b.HOME/"singlechange"
DIR.mkdir(exist_ok=True)
def path(tag,i):return DIR/f"{tag}_{i:05d}.npz"
def block(task):
    tag,i=task;f=path(tag,i)
    src=r.path(tag,i,"base",4101,64)
    stamp=np.array([*r.sig(),sha(src),sha(data.data_path(tag,i)),sha(Path(__file__))])
    if f.exists():
        with np.load(f) as x:np.testing.assert_array_equal(x["sig"],stamp)
        return
    with np.load(src) as x:ids=x['refit_actions'];base=x["refit_score"]
    raw=data.readpath(data.data_path(tag,i))
    select=lambda k:raw[k][:,::data.N].reshape(-1,raw[k].shape[-1])
    d,u,c=map(select,("d","z","c"));n=len(u)
    step=raw["step"].astype(np.float32).astype(float).repeat(6)  # exactly the value sent by the policy
    multipliers=np.array([0.,-1.,1.,-2.,2.])
    change=multipliers[ids][:,None,None].repeat(12,1).repeat(5,2)
    for t in range(12):change[:,t,:,t]=multipliers
    off=change.reshape(n,60,12).repeat(2,2)*step[:,None,None]
    y=b.run(d,u,c,off,sub=4)[2].reshape(n,12,5,14)
    keep=np.take_along_axis(y,ids[:,:,None,None],axis=2)[:,:,0]
    np.testing.assert_allclose(keep,np.broadcast_to(base[:,None],keep.shape),atol=1e-9,rtol=1e-8)
    save(f,sig=stamp,delta=y-base[:,None,None],ids=ids)
def main(tag):
    verify();b.function()
    check(tag in ("pilot","dev"),"development")
    tasks=[(tag,i) for i in range(0,b.SPLITS[tag][1],32)]
    with ProcessPoolExecutor(int(os.getenv("AS_WORKERS",18))) as pool:
        for j,_ in enumerate(pool.map(block,tasks)):
            if j%8==0: print(tag,j,flush=True)
    y=np.concatenate([np.load(path(*job))["delta"] for job in tasks])
    legal=(y[:,:,:,r.online.BUDGET]<=1.e-10).all(-1)
    gain=np.maximum(0,np.where(legal,-y[:,:,:,0],0.).max(2))
    best=gain.max(1)
    free=np.maximum(0,-y[:,:,:,0].min((1,2)))
    table={}
    for i,key in enumerate((*b.FAMILY,"all")):
        sl=slice(i,None,6) if i<6 else slice(None)
        table[key]=dict(free=float(free[sl].mean()),feasible=float(best[sl].mean()),count=int((best[sl]>1.e-7).sum()),
                        above01=int((best[sl]>.1).sum()),above1=int((best[sl]>1.).sum()),
                        bytime=gain[sl].mean(0).tolist())
    report("b2_fixedsuffix_"+tag,source=sha(Path(__file__)),n=len(y)//6,values=table)
    print(table['all'])
if __name__=="__main__":
    for tag in sys.argv[1:]:main(tag)
