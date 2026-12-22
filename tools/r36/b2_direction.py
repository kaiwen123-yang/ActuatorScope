"""Schur-scaled causal evidence and candidate effects at all 12 different decision times."""
from common import *
import b2_fork as fork, b2_plant as b,b2_inverse as inv
from concurrent.futures import ProcessPoolExecutor
import ctypes as ct,sys
from functools import lru_cache

DIR=b.HOME/"directions";DIR.mkdir(exist_ok=True)
SRC=b.SRC.split('extern "C"')[0]+r"""
extern "C" void local(int n,double *par,double *center,double *ref,double *actions,double *dist,
               double eps,double* measure,double* result){
 for(int j=0;j<n;j++){
   auto nom=par+j*13;auto cmd=ref+j*60;
   int turn=j%12;
   int end=360+turn*20;
   auto previous=actions+12*j;
   for(int t=0;t<33;t++){
     auto z=center+j*16;
     double u[16];copy(z,z+16,u);
     if(t)u[(t-1)%16]+=(t>16?-eps:eps);
     World w(nom,u,nom[12]>.5);
     State state;
     for(int k=0;k<end;k++){
       auto a=w.at(k); if(k==240)w.reset(state.x);
       int d=k-a.lag;
       double r=d<0?0:cmd[d/10]+(d<360?0.:previous[(d-360)/20]);
       state.ms(a,r,cmd[k/10],k,2);
       if(k%10==9){
         auto v=measure+((j*33+t)*60+k/10)*2;v[0]=state.x[0];v[1]=state.x[4];
       }
     }
     for(int l=0;l<5;l++){
       State trial=state;
       const double scale[5]={0.,-1.,1.,-2.,2.};
       double add=scale[l]*dist[j];
       for(int k=end;k<600;k++){
          auto a=w.at(k);
          int d=k-a.lag;
          double offset=d<end?(d<360?0.:previous[(d-360)/20]):(d<end+20?add:0.);
          trial.ms(a,cmd[d/10]+offset,cmd[k/10],k,2);
       }
       trial.fill(result+((j*33+t)*5+l)*14);
     }
   }
 }
}
"""
@lru_cache(1)
def func():
    fn=ct.CDLL(str(b.compile_kernel(SRC,"causal_direction"))).local
    fn.argtypes=[ct.c_int]+[ct.c_void_p]*5+[ct.c_double,ct.c_void_p,ct.c_void_p];fn.restype=None
    return fn

def run(d,z,c,applied,step,y,sd,eps=.02):
    # Only applied commands before turn k enter the C function. Unknown later reports are masked.
    n=len(d);check(z.shape==(n,12,16) and applied.shape==(n,12) and y.shape==(n,60,2),"history")
    D=d.repeat(12,0);S=sd.repeat(12,0)
    args=[np.ascontiguousarray(v,dtype=np.float64)for v in (D,z,c.repeat(12,0),applied.repeat(12,0),step.repeat(12))]
    raw=np.zeros((n*12,33,60,2));pay=np.empty((n*12,33,5,14))
    func()(n*12,*[x.ctypes.data for x in args],eps,raw.ctypes.data,pay.ctypes.data)
    valid=np.arange(60)[None,:]<(36+2*(np.arange(12*n)%12))[:,None]
    deviation=np.sqrt(S**2+b.QUANT**2/12)
    e=np.where(valid[:,:,None],y.repeat(12,0)-raw[:,0],0.)/deviation[:,None]
    J=(raw[:,1:17]-raw[:,17:])/(2*eps)/deviation[:,None,None]
    J=J.reshape(n*12,16,120)
    weight=5/(4+e.reshape(n*12,120)**2)
    weighted=J*weight[:,None,:]
    F=weighted@J.transpose(0,2,1)+np.eye(16)[None]*inv.prior(D)[:,None]
    cov=np.linalg.inv(F)
    sigma=np.sqrt(np.diagonal(cov,axis1=1,axis2=2))
    axis=cov/sigma[:,:,None]
    predicted=(axis@J).reshape(n*12,16,60,2)
    signed=(predicted*(weight.reshape(n*12,60,2)*e)[:,None])
    # Split information by sensor and physical time, preserving event ordering.
    tau=np.arange(60)[None];t0=(36+2*(np.arange(n*12)%12))[:,None]
    masks=np.stack([np.broadcast_to(w,valid.shape)for w in (tau<12,(tau>=12)&(tau<24),(tau>=24)&(tau<30),
           (tau>=30)&(tau<36),(tau>=36)&(tau<t0-4),(tau>=np.maximum(36,t0-4))&(tau<t0))],2)
    np.testing.assert_array_equal(masks.sum(-1),valid.astype(int))
    def reduce(v):return np.einsum("ndtj,ntk->ndkj",v,masks.astype(float))
    read=np.concatenate([np.arcsinh(reduce(signed)),np.log1p(reduce(predicted**2))],3)
    derivatives=(pay[:,1:17,:,:5]-pay[:,17:,:,:5])/(2*eps)
    diffs=derivatives-derivatives[:,:,:1]
    G=(axis@diffs.reshape(12*n,16,25)).reshape(12*n,16,5,5)
    scaled=G/np.array([.8,.06,.018,.035,.012])
    # The teacher reference supplies none of these columns.
    cast=lambda v:v.reshape(n,12,*v.shape[1:]).astype('f')
    return dict(read=cast(read),width=cast(sigma),G=cast(np.arcsinh(scaled)),open_cpu=cast(pay[:,0]),
                latest=cast(e[np.arange(n*12),t0[:,0]-1]),residual=cast(np.arcsinh(e)))
def sig():return [*fork.src(),sha(Path(__file__))]
def path(tag,i):return DIR/f"{tag}_{i:05d}.npz"
def create_inputs(tag,i):
    d,_,c,sd,_,step,_=fork.inputs(tag,i)
    with np.load(fork.path(tag,i)) as h:
        np.testing.assert_array_equal(h["sig"],fork.stamp(tag,i))
        act=h['actions'];prec=step.astype('f').astype(float)
        delta=np.array([0,-1,1,-2,2])[act]*prec[:,None]
        return d,h['estimate'],c,delta,prec,h["measured"],sd,h["open"]
def block(job):
    tag,i=job;f=path(tag,i);stamp=np.array([*sig(),sha(fork.path(tag,i))])
    if f.exists():
        with np.load(f) as z:np.testing.assert_array_equal(z["sig"],stamp)
        return
    *args,raw=create_inputs(tag,i)
    out=run(*args)
    if i==0:
        alt=[v[:4].copy() for v in args]
        alt[1][:,1:]=0.;alt[3][:,:]=.02;alt[5][:,36:]=np.nan
        checks=run(*alt)
        for name in out:np.testing.assert_allclose(out[name][:4,0],checks[name][:,0],atol=1.e-6)
    check(all(np.isfinite(x).all() for x in out.values()),"finite")
    delta=abs(out.pop('open_cpu')-raw).max((0,1,2))
    check(delta[0]<.005 and delta[1]<.0005,"CPU/GPU")
    z={k:v.astype(np.float16) for k,v in out.items()}
    save(f,sig=stamp,comparison=delta,**z)
def main(tags):
    verify();func()
    tasks=[(k,i) for k in tags for i in range(0,b.SPLITS["fit" if k in ("pair","explore") else k][1],32)]
    t0=time.monotonic()
    with ProcessPoolExecutor(int(os.getenv("AS_WORKERS",17))) as pool:
        for i,_ in enumerate(pool.map(block,tasks)):
            if i%8==0:print("local",i+1,len(tasks),round(time.monotonic()-t0,2),flush=True)
if __name__=="__main__":main(sys.argv[1:])
