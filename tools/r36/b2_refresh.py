"""Same committed first action, four new reports. Warm-started reference refits all observations once."""
from common import *
import b2_plant as b,b2_data as data,b2_inverse as inv,b2_points as pnt
import ctypes as ct
from concurrent.futures import ProcessPoolExecutor
import sys
DIR=b.HOME/"advance"
DIR.mkdir(exist_ok=True)
def source():return [*pnt.sig(),sha(Path(__file__))]
def path(tag,i):return DIR/f"{tag}_{i:05d}.npz"
def simulate(d,z,c,sub=2):
    n=len(d)
    check(d.shape==(n,13) and z.shape==(n,16) and c.shape==(n,60),"shape")
    obs=np.empty((n,40,2));state=np.empty((n,12))
    args=[np.ascontiguousarray(v,dtype=np.float64) for v in (d,z,c,obs,state)]
    b.function()(n,0,sub,400,args[0].ctypes.data,args[1].ctypes.data,args[2].ctypes.data,None,
                 args[3].ctypes.data,args[4].ctypes.data,None,None)
    check(np.isfinite(obs).all(),"finite")
    return obs

def refit(d,cmd,meas,std,z0,times=4):
    # Work from the original prior, optimizing the full new window; z0 is an initial point only.
    n=len(d);z=z0.copy()
    sd=(std**2+b.QUANT**2/12)**.5
    prec=inv.prior(d);eps=.018
    disturb=np.r_[np.zeros((1,16)),np.eye(16)*eps,-np.eye(16)*eps]
    scales=np.array([1.,.5,.2,.08])
    def e(batch):
        h=batch.shape[1]
        y=simulate(d.repeat(h,0),batch.reshape(-1,16),cmd.repeat(h,0))
        return ((y.reshape(n,h,40,2)-meas[:,None])/sd[:,None,None]).reshape(n,h,80)
    for j in range(times):
        raw=e(z[:,None]+disturb)
        r=raw[:,0];J=(raw[:,1:17]-raw[:,17:])/(2*eps)
        W=J*(5/(4+r**2))[:,None]
        H=W@J.swapaxes(1,2)+np.eye(16)[None]*prec[:,None]
        g=W@r[:,:,None]+(z*prec)[:,:,None]
        damping=.05/(j+1)*np.diagonal(H,axis1=1,axis2=2)+.08
        step=np.linalg.solve(H+np.eye(16)[None]*damping[:,None],g).transpose(0,2,1)
        test=(z[:,None]-step*scales[:,None]).clip(-1.,1.)
        test=np.where(prec[:,None]>1.e6,0.,test)
        values=inv.energy(test,e(test),prec)
        old=inv.energy(z[:,None],raw[:,:1],prec)[:,0]
        z=np.where((values.min(1)<old)[:,None],test[np.arange(n),values.argmin(1)],z)
    return z
def create(inputs,initial,full):
    d,c,y,sd,step=inputs
    n=len(d)
    u=initial.copy()
    first=b.actions(step,b.GRID[::5])
    commands=c[:,None,:].repeat(5,1)
    commands[:,:,36:40]+=first[:,:,:4]
    corrected=[]
    for j in range(5):
        sensor=np.concatenate([y,full[:,j]],1)
        estimate=refit(d,commands[:,j],sensor,sd,u)
        corrected.append(estimate)
    return np.stack(corrected,1)

def block(job):
    tag,i=job
    dest=path(tag,i)
    stamp=np.array([*source(),sha(data.data_path(tag,i)),sha(pnt.path(tag,i))])
    if dest.exists():
        with np.load(dest) as z:np.testing.assert_array_equal(z["sig"],stamp)
        return
    raw=data.readpath(data.data_path(tag,i))
    view=lambda k:raw[k][:,::data.N].reshape(-1,raw[k].shape[-1])
    d,c=view("d"),view("c")
    n=len(d)
    y=raw["h"][:,::data.N].reshape(n,36,2)
    sd=raw["sd"].repeat(6,0);step=raw["step"].repeat(6)
    # Plant-side callback used only to generate a matching set of four post-decision reports.
    true=view("z");cmd=c[:,None,:].repeat(5,1)
    cmd[:,:,36:]+=b.actions(step,b.GRID[::5])
    val=simulate(d.repeat(5,0),true.repeat(5,0),cmd.reshape(-1,60),sub=4).reshape(n,5,40,2)
    eps=raw["eps"].repeat(6,0)[:,:40]
    reports=b.quant(val,eps[:,None],sd[:,None,None,:])
    check((reports[:,:,:36]==y[:,None]).all(),"shared prefix")
    extra=reports[:,:,36:].copy()
    with np.load(pnt.path(tag,i)) as z:initial=z["models"][:,-1].astype(float)
    est=create((d,c,y,sd,step),initial,extra)
    # Re-evaluate predicted burden against the original reference and the five continuations.
    # Never replace paid prefixes when comparing the candidate suffixes.
    vals=[]
    for j in range(5):
        plans=np.concatenate([np.zeros((1,2)),b.GRID[j*5:j*5+5]])
        vals.append(b.run(d,est[:,j],c,b.actions(step,plans))[2])
    forecast=np.stack(vals,1)
    save(dest,sig=stamp,new=extra.astype("f"),xyz=est.astype('f'),pred=forecast)
def main(tags):
    verify();b.function()
    tasks=[(tag,i) for tag in tags for i in range(0,b.SPLITS[tag][1],32)]
    with ProcessPoolExecutor(int(os.getenv("AS_WORKERS",19))) as pool:
        for i,_ in enumerate(pool.map(block,tasks)):
            if i%8==0:print(i+1,len(tasks),flush=True)
    print("done")
if __name__=="__main__":main(sys.argv[1:])
