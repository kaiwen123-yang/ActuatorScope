"""Synthetic independent-reset calibration. Compare equal squared command sums only."""
from common import *
import abc_plant as p,abc_point as pt,abc_info as obs,abc_score as sc
import ctypes as ct,subprocess
from concurrent.futures import ProcessPoolExecutor
SEED=370143
FOLDER=p.BASE/"reset"
FOLDER.mkdir(exist_ok=True)
SRC=pt.PREFIX.replace('for(int t=0;t<240;t++){','double ip=0,lim=0;for(int t=0;t<240;t++){').replace(
   'if(t%10==9){','ip=max(ip,abs(x[4]));lim+=abs(a.kp*(x[5]-x[0])-a.kd*x[1])>=a.kt*a.imax;if(t%10==9){').replace(
   'copy(x,x+7,state+7*j);','state[2*j]=ip;state[2*j+1]=lim/240;')
LIB=FOLDER/("channel_"+hashlib.sha256(SRC.encode()).hexdigest()[:12]+".so")
def readings(bank,cmd,sub):
    n=len(bank)
    a=np.empty((n,128,24,2));stats=np.zeros((n,128,2))
    arrays=[bank,cmd.repeat(128,0),a,stats]
    check(all(x.flags.c_contiguous and x.dtype==float for x in arrays),"ABI")
    fn=ct.CDLL(str(LIB)).simulate
    fn.argtypes=[ct.c_int,ct.c_int]+[ct.c_void_p]*6;fn.restype=None
    fn(n*128,sub,*[x.ctypes.data for x in arrays],None,None)
    check(np.isfinite(a).all() and (stats[:,:,0]>0).all(),"trace")
    return a,stats

def block(i):
    sig=[sha(Path(f)) for f in (__file__,p.__file__,pt.__file__,obs.__file__)]
    f=FOLDER/f"{i:04d}.npz"
    if f.exists():
        with np.load(f) as q:
            np.testing.assert_array_equal(q['sig'],sig);return q['data'],q['stress']
    n=16;ix=np.arange(n)
    par,c,_=p.design(SEED,i,n)
    bank=np.tile(par,(1,4,1))
    ids=np.arange(128);mask=(ids&32)>0
    bank[:,:,9]=par[:,(ids>>5)&1,9];bank[:,:,3]=par[:,((ids>>6)&1)*16,3]
    rng=np.random.default_rng([SEED,i,918])
    wid=rng.integers(128,size=n)
    low=np.zeros_like(c);high=low.copy()
    low[:,:24]=.035*np.repeat([1.,-1.,1.,-1.],6)
    high[:,[4,16]]=.035*np.sqrt(12.)*np.array([1.,-1.])
    np.testing.assert_allclose((low**2).sum(1),(high**2).sum(1))
    eps=rng.normal(size=(n,24,2));cal_eps=rng.normal(size=eps.shape)
    teacher=[];pred=[];stress=[]
    for cmd in [c,low,high]:
        full,meter=readings(bank,cmd,4)
        teacher.append(full[ix,wid]);stress.append(meter[ix,wid])
        pred.append(readings(bank,cmd,2)[0])
    target=[]
    for ratio in (.5,1.,1.5):
        cmd=c.repeat(4,0);cmd[:,44]*=ratio
        model=p.simulate(bank.reshape(-1,32,16),cmd,2)
        np.testing.assert_array_equal(model[0].reshape(n,128,24,2),pred[0])
        forecast=obs.price(model[-1]).mean(-1).reshape(n,128,9)
        single=np.broadcast_to(bank[ix,wid,None,:],(n,32,16))
        actual=p.simulate(single,c.copy()*np.array([1.]*44+[ratio,1.]),4)
        np.testing.assert_array_equal(actual[0][:,0],teacher[0])
        truth=obs.price(actual[-1][:,0]).mean(-1)
        target.append((forecast,truth))
    data=[]
    for ch in ("clean","coarse"):
        sd=np.asarray(obs.CHANNELS[ch])
        def likelihood(k):
            y=teacher[k]+sd*(eps if k==0 else cal_eps)
            y=np.rint(y/obs.QUANT)*obs.QUANT
            return obs.loglike(pred[k],y,sd).sum((-1,-2))
        base=likelihood(0)
        records=[]
        for k in range(3):
            mass=obs.softmax(base+(likelihood(k) if k else 0),axis=1)
            result=[]
            for price,truth in target:
                predcost=obs.costs(mass,price);act=predcost.argmin(1)
                limited=(mass[:,:,None]*price)
                value=predcost.min(1)-sum(limited[:,part].sum(1).min(1) for part in (mask,~mask))
                check(value.min()>-1e-8,"EVPI")
                losses=obs.picked(truth,act)-truth.min(1)
                weight=mass[:,mask].sum(1)
                result.append(np.stack([losses,value,act,(weight-mask[wid])**2],1))
            records.append(np.stack(result,1))
        data.append(np.stack(records,1))
    data=np.stack(data,1);stress=np.stack(stress,1)
    save(f,sig=np.array(sig),data=data,stress=stress)
    return data,stress

def main():
    p.build()
    if not LIB.exists():
        tmp=LIB.with_suffix(f".{os.getpid()}.part")
        subprocess.run(["g++","-O3","-ffp-contract=off","-std=c++17","-shared","-fPIC","-x","c++","-","-o",str(tmp)],
                       input=SRC,text=True,check=True)
        tmp.replace(LIB)
    with ProcessPoolExecutor(int(os.getenv("AS_WORKERS",18))) as pool:
        vals=list(pool.map(block,range(0,2048,16)))
    x,meter=[np.concatenate(v) for v in zip(*vals)]
    w=sc.draws(len(x));out={}
    for j,ch in enumerate(("clean","coarse")):
        table={}
        for k,name in enumerate(("0.5","1.0","1.5")):
            v=x[:,j,:,k]
            diffs={}
            for a,b in [(0,1),(0,2),(1,2)]:
                delta=v[:,a,0]-v[:,b,0]
                diffs[f"{a}-{b}"]=dict(gain=float(delta.mean()),ci=np.quantile(w@delta,[.025,.975]).tolist(),
                    better=int((delta>1e-7).sum()),worse=int((delta< -1e-7).sum()),
                    switch=int((v[:,a,2]!=v[:,b,2]).sum()))
            table[name]=dict(regret=v[:,:,0].mean(0).tolist(),remaining_limit=v[:,:,1].mean(0).tolist(),
                             brier=v[:,:,3].mean(0).tolist(),contrasts=diffs)
        out[ch]=table
    report("abc_reset",parents=len(x),seed=SEED,views=out,groups=["no extra","spread","compact"],
           source=sha(Path(__file__)),stress=meter.mean(0).tolist())
if __name__=="__main__":verify();main()
