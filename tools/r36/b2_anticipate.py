"""Observable-only anticipation. Reprice an intervention on earlier controls' virtual plans.
The re-priced continuations here keep the *predicted* remaining commands fixed."""
from common import *
import b2_valuebase as v,b2_wait_data as wait,b2_plant as b,b2_fork as f
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
import ctypes as ct,sys
DIR=b.HOME/"anticipate"
DIR.mkdir(exist_ok=True)
SRC=b.SRC.split('extern "C"')[0]+r"""
extern "C" void future(int n,double* par,double* latent,double* ref,double* steps,int* turn,
                       int* path,double *baseline,double* alternative){
    double mult[5]={0.,-1.,1.,-2.,2.};
    for(int j=0;j<n;j++){
       auto d=par+j*13;
       World w(d,latent+16*j,d[12]>.5);
       auto act=path+j*12;
       auto c=ref+60*j;
       auto command=[&](int index,int override_at,int override_id){
          if(index<0)return 0.;
          if(index<360)return c[index/10];
          int a=(index-360)/20;
          return c[index/10]+steps[j]*mult[a==override_at?override_id:act[a]];
       };
       State trace;
       for(int t=0;t<600;t++){
          auto a=w.at(t);if(t==240)w.reset(trace.x);
          if(t>=360&&t%20==0&&(t-360)/20>turn[j]){
             int k=(t-360)/20;
             for(int h=0;h<5;h++){
                State q=trace;
                for(int u=t;u<600;u++){
                   auto p=w.at(u);
                   q.ms(p,command(u-p.lag,k,h),c[u/10],u,2);
                }
                q.fill(alternative+((j*12+k)*5+h)*14);
             }
          }
          trace.ms(a,command(t-a.lag,-1,0),c[t/10],t,2);
       }
       trace.fill(baseline+j*14);
    }
}
"""
@lru_cache(1)
def engine():
    fn=ct.CDLL(str(b.compile_kernel(SRC,"future"))).future
    fn.argtypes=[ct.c_int]+[ct.c_void_p]*8;fn.restype=None
    return fn
def reprice(d,z,ref,step,tick,actions):
    n=len(tick)
    check(actions.shape==(n,12) and z.shape==(n,16) and (actions>=0).all() and (actions<5).all(),"forecast plan")
    raw=[np.ascontiguousarray(x,dtype=float)for x in (d,z,ref,step)]
    raw.extend(np.ascontiguousarray(x,dtype=np.int32)for x in (tick,actions))
    orig=np.empty((n,14));alt=np.zeros((n,12,5,14))
    if n:engine()(n,*[x.ctypes.data for x in (*raw,orig,alt)])
    valid=np.arange(12)[None]>tick[:,None]
    recovered=alt[np.arange(n)[:,None],np.arange(12),actions]
    check((np.abs(recovered-orig[:,None])*valid[:,:,None]).max(initial=0)<1.e-10,"frozen identity")
    return orig[:,v.IDX],(alt-orig[:,None,None])[:,:,:,v.IDX]*valid[:,:,None,None]
def raw(tag,i):
    d,_,ref,sd,_,step,_=f.inputs(tag,i)
    with np.load(f.path(tag,i)) as q,np.load(v.virt.dest(tag,i,9)) as a:
        np.testing.assert_array_equal(q["sig"],f.stamp(tag,i))
        np.testing.assert_array_equal(a["sig"],[*v.virt.signature(),"9",sha(f.path(tag,i))])
        return (d,q["estimate"],ref,step.astype('f').astype(float),q["actions"].astype(int),
                q["default"].astype(int),a["frontier"],a["available"],a["action"].astype(int),a["y"][...,:9].astype(float))
def anticipation(d,z,ref,step,past,refid,threshold,available,tape,virtual):
    n=len(d);price=v.candidates(virtual,refid)["robust"]
    # This routine never requests later eligibility or labels.
    elig=(price[...,1:]<=1.e-8).all(-1)&(price[...,0]<-1.e-6)
    r,k=np.nonzero(elig.any(-1))
    a=np.where(elig,price[...,0],np.inf).argmin(-1)[r,k]
    w=(np.arange(8)+.5)/8.
    low=threshold[r,k,0].clip(-1,1)
    worlds=np.repeat(z[r,k,None,:],8,1).astype(float)
    worlds[:,:,2]=np.where(available[r,k,None],low[:,None]+(1-low[:,None])*w,worlds[:,:,2])
    plan=tape[r,k,1:,refid[r,k]]
    check(plan.shape==(len(r),8,12),"virtual commands")
    seen=np.arange(12)[None,None,:]<k[:,None,None]
    rolled=np.where(seen,past[r,None],plan)
    chosen=np.where(seen,past[r,None],tape[r,k,1:,a])
    rep=lambda x:np.repeat(x,8,axis=0)
    base,delta=reprice(rep(d[r]),worlds.reshape(-1,16),rep(ref[r]),rep(step[r]),rep(k),rolled.reshape(-1,12))
    err=abs(base.reshape(-1,8,9)-virtual[r,k,1:,refid[r,k]]).max((0,1),initial=0.)
    check(err[0]<.01 and err[1]<.002 and err[3]<.002,"independent integration")
    changes=delta.reshape(-1,8,12,5,9)
    def best(q):
        ok=(q[...,1:]<=1.e-8).all(-1)&(q[...,0]<-1.e-6)
        idx=np.where(ok,q[...,0],np.inf).reshape(len(r),60).argmin(-1)
        valid=ok.any((1,2))
        later=q[np.arange(len(r)),idx//5,idx%5]*valid[:,None]
        gap=(1.*(idx//5-k)*valid/12.)[:,None]
        return np.column_stack([later/v.UNIT,gap,ok.sum((1,2))/12.])
    def encode(commands):
        m=np.array([0.,-1,1,-2,2])[commands]*step[r,None,None]/.03
        return np.column_stack([m.mean(1),m.std(1)])
    metrics=np.column_stack([best(changes.max(1)),best(changes.mean(1)),best(changes[:,0]),
                              encode(rolled),encode(chosen),price[r,k,a]/v.UNIT])
    signals=np.zeros((n,12,90),dtype='f')
    signals[r,k]=metrics
    check(np.isfinite(signals).all(),"finite")
    return signals,err
def src():return [*v.virt.signature(),sha(Path(v.__file__)),sha(Path(__file__))]
def sig(tag,i):return np.array([*src(),sha(f.path(tag,i)),sha(v.virt.dest(tag,i,9))])
def path(tag,i):return DIR/f"{tag}_{i:05d}.npz"
def run(job):
    tag,i=job;p=path(tag,i)
    if p.exists():
        with np.load(p) as q:np.testing.assert_array_equal(q["sig"],sig(tag,i))
        return
    x=raw(tag,i);q,e=anticipation(*x)
    if i==0:
        for cut in (0,4,8,10):
            alt=[a.copy()for a in x]
            alt[4][:,cut:]=0
            for j in (1,5,6,7,8,9):alt[j][:,cut+1:]=0
            z,_=anticipation(*alt)
            np.testing.assert_array_equal(z[:,:cut+1],q[:,:cut+1])
    save(p,sig=sig(tag,i),values=q,error=e)
def read(tag):
    ys=[];err=[]
    n=b.SPLITS["fit" if tag=="pair" else tag][1]
    for i in range(0,n,32):
        with np.load(path(tag,i)) as z:
            np.testing.assert_array_equal(z["sig"],sig(tag,i));ys.append(z["values"]);err.append(z["error"])
    return np.concatenate(ys),np.max(err,axis=0)
def main(tags):
    verify();engine()
    jobs=[(tag,i) for tag in tags for i in range(0,b.SPLITS["fit" if tag=="pair" else tag][1],32)]
    tic=time.monotonic()
    with ProcessPoolExecutor(int(os.getenv("AS_WORKERS",16))) as pool:
        for j,_ in enumerate(pool.map(run,jobs)):
            if j%32==0:print(j,len(jobs),round(time.monotonic()-tic,1),flush=True)
    for tag in tags:
        q,e=read(tag)
        print(tag,[(q[...,i]<0).sum() for i in (0,11,22,81)],e,flush=True)
if __name__=="__main__":main(sys.argv[1:])
