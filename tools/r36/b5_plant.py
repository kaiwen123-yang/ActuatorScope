"""Delayed co-moving payload, rate onset and incomplete release. Shares the ABC2 integrator and metrics."""
from common import *
import b2_plant as b,b2_data as data,b2_valuebase as value
from concurrent.futures import ProcessPoolExecutor
import ctypes as ct,sys
from functools import lru_cache
ROOT=b.HOME/"event_time"
ROOT.mkdir(exist_ok=True)
NAMES=(*b.LATENT,"load_onset_ms","rate_onset_ms","rise_duration_ms")
SETS={k:b.SPLITS[k]for k in ("dev","cal","pilot")}
SETS["train"]=(380041,32768)
def source():
    text=b.SRC
    changes=[
       ("double jump,drive,limit,damp,z[5];","double jump,drive,limit,damp,z[5],tl,td,period;"),
       ("for(int k=0;k<5;k++)z[k]=u[k+6];","for(int k=0;k<5;k++)z[k]=u[k+6]; tl=u[16];td=u[17];period=u[18];"),
       ("double phase=(tick-240+.5)/360.;","double phase=min(1.,max(0.,(tick-td+.5)/period));"),
       ("a.jl*=1.+jump;","if(tick>=tl)a.jl*=1.+jump;"),
       ("u+j*16,par[12]>0","u+j*19,par[12]>0")]
    for old,new in changes:
        check(text.count(old)==1,"kernel structure")
        text=text.replace(old,new)
    return text
SRC=source()
def src():return [*data.sig(),sha(Path(__file__))]
@lru_cache(1)
def kernel():
    fn=ct.CDLL(str(b.compile_kernel(SRC,"onset"))).simulate
    fn.argtypes=[ct.c_int]*4+[ct.c_void_p]*8;fn.restype=None
    return fn
def run(d,z,c,actions=None,sub=4,ticks=360,feedback=False):
    n=len(c);count=0 if actions is None else actions.shape[1]
    check(z.shape==(n,19)and d.shape==(n,13)and c.shape==(n,60),"dimensions")
    check((z[:,18]>0).all()and(z[:,16:18]>=240).all()and np.abs(z[:,:16]).max()<=1.1,"domain")
    check(ticks in range(10,361,10) and sub in (2,4,8) and ((not count)or (ticks==360 and actions.shape==(n,count,24))),"clock")
    obs=np.empty((n,ticks//10,2));state=np.empty((n,12))
    scores=np.empty((n,count,14));packets=np.empty((n,count,24,2))if feedback else None
    inputs=[np.ascontiguousarray(x,dtype=float)if x is not None else None for x in (d,z,c,actions)]
    ptr=inputs+[obs,state,scores,packets]
    kernel()(n,count,sub,ticks,*[x.ctypes.data if x is not None else None for x in ptr])
    check(all(a is None or np.isfinite(a).all() for a in ptr),"integration")
    return obs,state,scores,packets
def draws(seed,i,count=32):
    base=b.draws(seed,i,count)
    rng=np.random.default_rng([seed,i,493])
    times=np.column_stack([rng.integers(240,461,32),rng.integers(240,421,32),rng.integers(100,301,32)])[:count]
    return base,times
def context(x,times,case,probe=0):
    d,z,c=data.context(x,case,probe)
    return d,np.column_stack([z,times]),c
def menu(step):
    x=np.zeros((len(step),49,24))
    for k in range(12):
        x[:,1+k*4:5+k*4,2*k:2*k+2]=step[:,None,None]*np.array([-1.,1.,-2.,2.])[None,:,None]
    return np.concatenate([x,b.actions(step)],1)
def repetition(seed,i):
    raw,times=draws(seed,i)
    d,z,c=[np.stack(a,1).reshape((32*6,-1))for a in zip(*[context(raw,times,j)for j in range(6)])]
    sd,eps=data.noise(seed,i)
    return d,z,c,sd.repeat(6,0),eps.repeat(6,0),raw["step"].repeat(6)
def check_common(seed,i):
    d,z,c,sd,eps,step=repetition(seed,i)
    same=z.copy()
    same[:,16:]=[240.,240.,360.]
    actions=menu(step)
    old=b.run(d,same[:,:16],c,actions,sub=4,feedback=True)
    now=run(d,same,c,actions,sub=4,feedback=True)
    for q,r in zip(old,now):np.testing.assert_array_equal(q,r)
    print("fixed source matched",seed,i,len(d),len(actions[0]),flush=True)
def path(tag,i):return ROOT/f"{tag}_{i:05d}.npz"
def sig(tag,i):return np.array([*src(),str(SETS[tag][0]),str(i)])
def block(item):
    tag,i=item;seed,n=SETS[tag]
    dst=path(tag,i)
    if dst.exists():
        with np.load(dst)as q:np.testing.assert_array_equal(q["sig"],sig(tag,i))
        return
    d,z,c,sd,eps,step=repetition(seed,i)
    menu0=menu(step)
    packets=[];metrics=[];latent=[]
    for code in range(3):
        x=z.copy()
        if code==1:x[:,11]*=-1
        if code==2:x[:,12:15]*=-1
        h,state,y,feedback=run(d,x,c,menu0,feedback=True)
        np.testing.assert_array_equal(y[:,0],y[:,49])
        used=np.concatenate([h,feedback[:,0]],1)
        sensor=b.quant(used,eps,sd[:,None])
        if code:
            when=x[:,15+code]
            inactive=(x[:,11 if code==1 else 12]==0.)
            known=(np.arange(1,61)[None]*10<=when[:,None])|inactive[:,None]
            np.testing.assert_array_equal(sensor[known],packets[0][known])
            np.testing.assert_array_equal(used[known],latent[0][known])
            np.testing.assert_array_equal(y[inactive],metrics[0][inactive])
            equal=(when>=360)|inactive
            np.testing.assert_array_equal(state[equal],base_state[equal])
        else:base_state=state
        metrics.append(y);packets.append(sensor);latent.append(used)
    save(dst,sig=sig(tag,i),nominal=d,world=z,reference=c,sd=sd,noise=eps,step=step,packets=np.stack(packets,1),
         metrics=np.stack(metrics,1))
def main(tags):
    verify();kernel();b.function()
    check(all(k in ("dev","cal","pilot")for k in tags),"simulation development only")
    if "pilot"in tags:check_common(SETS["pilot"][0],0)
    jobs=[(k,i)for k in tags for i in range(0,SETS[k][1],32)]
    tic=time.monotonic()
    with ProcessPoolExecutor(int(os.getenv("AS_WORKERS",14)))as pool:
        for i,_ in enumerate(pool.map(block,jobs)):
            if i%4==0:print(i,len(jobs),round(time.monotonic()-tic,1),flush=True)
    print("completed",len(jobs),round(time.monotonic()-tic,1),flush=True)
if __name__=="__main__":main(sys.argv[1:])
