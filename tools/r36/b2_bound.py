"""Privileged diagnostic of untriggered limit uncertainty. Not a decision rule or a training label."""
from common import *
import b2_plant as b,b2_data as data,b2_pointscore as ps
from concurrent.futures import ProcessPoolExecutor
import ctypes as ct,sys
from functools import lru_cache
DIR=b.HOME/"bound"
DIR.mkdir(exist_ok=True)
SRC=b.SRC.split('extern "C"')[0]+r"""
extern "C" void threshold(int n,int sub,double *d,double *u,double *cmd,double *result){
 for(int j=0;j<n;j++){
    auto z=u+j*16;auto p=d+j*13;World w(p,z,p[12]>.5);
    double x[7]={},cap=-1.,dt=.001/sub;
    for(int i=0;i<360;i++){
       if(i==240)w.reset(x);
       Plant a=w.at(i);
       double scale=a.imax/1.5;
       double r=i<a.lag?0:cmd[j*60+(i-a.lag)/10];
       for(int k=0;k<sub;k++){
         double dx[7],mid[7]; a.deriv(x,r,0.,dx);
         for(int m=0;m<7;m++)mid[m]=x[m]+.5*dt*dx[m];
         auto req=[&](double* v){return abs(a.kp*(v[5]-v[0])-a.kd*v[1])/a.kt;};
         cap=max(cap,2*(max(req(x),req(mid))/scale-1.));
         a.deriv(mid,r,0.,dx);
         for(int m=0;m<7;m++)x[m]+=dt*dx[m];
       }
    }
    result[j]=cap;
 }
}
"""
@lru_cache(None)
def fn():
    func=ct.CDLL(str(b.compile_kernel(SRC,"bounds"))).threshold
    func.argtypes=[ct.c_int]*2+[ct.c_void_p]*4;func.restype=None
    return func
def threshold(d,z,c):
    q=z.copy();q[:,2]=1.
    out=np.empty(len(d))
    args=[np.ascontiguousarray(x,dtype=np.float64)for x in (d,q,c,out)]
    fn()(len(d),4,*[x.ctypes.data for x in args])
    check(np.isfinite(out).all(),"threshold")
    return out

def moments(d,z,c,step,cap,N):
    n=len(d);points,w=np.polynomial.legendre.leggauss(N);w=w/2
    zz=z[:,None].repeat(N,1);floor=np.minimum(cap,1)
    zz[:,:,2]=floor[:,None]+(1.-floor[:,None])*(points+1)/2
    h,_,y,post=b.run(d.repeat(N,0),zz.reshape(-1,16),c.repeat(N,0),
                     b.actions(step.repeat(N)),4,feedback=True)
    h=h.reshape(n,N,36,2)
    # Upper end clipped means excluded, lower bound contributes zero.
    check(float(abs(h-h[:,:1]).max())<1.e-12,"not identical")
    q=y.reshape(n,N,25,14)
    rms=q[...,0]
    ds=q[...,ps.BURDEN]-q[:,:,:1,ps.BURDEN]
    ok=(ds<=1.e-10).all(3)
    known=(np.where(ok,rms,np.inf).min(2)*w).sum(1)
    mean=(rms*w[:,None]).sum(1)
    full=np.where(ok.all(1),mean,np.inf).min(1)
    blind=mean.min(1)
    lower=blind-(rms.min(2)*w).sum(1)
    check(np.min(lower)>-1e-8 and np.min(full-known)>-1e-8,"upper")
    # Given the first action, how much does knowledge from perfect resolution at 40 ms help?
    table=rms.reshape(n,N,5,5)
    rec=(table.min(3)*w[:,None]).sum(1).min(1)
    live=post.reshape(n,N,5,5,24,2)[:,:,:,:,0:4]
    check((live==live[:,:,:,:1]).all(),"suffix leak")
    # No learning across first actions. Indistinguishable prefixes share second actions.
    same=(live==live[:,:1]).all((1,3,4,5))
    limited=np.where(same,mean.reshape(n,5,5).min(2),(table.min(3)*w[:,None]).sum(1)).min(1)
    pq=rms.argmin(2)
    disagree=(pq!=pq[:,:1]).any(1)
    return np.stack([lower,full-known,blind-rec,blind-limited,disagree,same.mean(1)],1)
def block(job):
    tag,i=job;f=data.data_path(tag,i);path=DIR/f"{tag}_{i:05d}.npz"
    ids=np.array([*data.sig(),sha(f),sha(Path(__file__))])
    if path.exists():
        with np.load(path) as a:np.testing.assert_array_equal(a["sig"],ids)
        return
    raw=data.readpath(f)
    select=lambda k:raw[k][:,::data.N].reshape(-1,raw[k].shape[-1])
    d,z,c=map(select,("d","z","c"))
    cap=threshold(d,z,c)
    weight=(1-np.minimum(cap,1))*.5
    step=raw["step"].repeat(6)
    terms=[moments(d,z,c,step,cap,k) for k in (12,24)]
    save(path,sig=ids,low=terms[0],hi=terms[1],mass=weight,seen=(z[:,2]<cap))
def summarize(tag):
    paths=[DIR/f"{tag}_{i:05d}.npz" for i in range(0,b.SPLITS[tag][1],32)]
    raw=[]
    for f in paths:
        with np.load(f) as z:raw.append({k:z[k]for k in ("low","hi","mass","seen")})
    q={k:np.concatenate([r[k]for r in raw]) for k in raw[0]}
    out={}
    for k,m in enumerate((*b.FAMILY,"all")):
        ix=slice(k,None,6) if k<6 else slice(None)
        w=q["mass"][ix,None];v=q["hi"][ix]
        out[m]=dict(never_triggered=float(w.mean()),triggered=int(q["seen"][ix].sum()),count=len(v),
                   values=(w*v).mean(0).tolist(),refinement=(w*abs(v-q["low"][ix])).mean(0).tolist())
    report("b2_bound_"+tag,groups=out,source=sha(Path(__file__)),parents=b.SPLITS[tag][1],labels=[
        "oracle_unconstrained","shared_feasible_gap","perfect_after_first","perfect_except_identical","different_pick","same_prefix"])
    print(tag,out["all"])
if __name__=="__main__":
    verify();fn();b.function()
    for tag in sys.argv[1:]:
        check(tag in ('dev','pilot'),"development only")
        with ProcessPoolExecutor(int(os.getenv("AS_WORKERS",19))) as pool:
            for i,_ in enumerate(pool.map(block,[(tag,i)for i in range(0,b.SPLITS[tag][1],32)])):
                if i%4==0:print(tag,i,flush=True)
        summarize(tag)
