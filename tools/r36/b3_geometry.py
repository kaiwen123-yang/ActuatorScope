"""What effective current ceilings produce exactly the same trajectory? No access to future data.
Slope samples are deterministic sections through a continuous region, not posterior atoms."""
from common import *
import b2_plant as b,b2_fork as f
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
import ctypes as ct,sys
DIR=b.HOME/"profiles"
DIR.mkdir(exist_ok=True)
MAG=.22+.78*(np.arange(8)+.5)/8
GRID=np.r_[0.,-MAG[::-1],MAG]
# For each x(0), preserve the actual constrained request at every integration substage.
SRC=b.SRC.split('extern "C"')[0]+r"""
extern "C" void sections(int n,int m,int sub,double* par,double* latent,double* cmd,int* cut,
                  double* rates,double* floors,double* caps,double* observations,double* info){
 for(int j=0;j<n;j++){
    auto d=par+13*j;auto z=latent+16*j;
    World w(d,z,d[12]>.5);
    auto c=cmd+60*j;
    auto low=floors+m*j;auto high=caps+m*j;
    auto r=rates+m*j;
    double x[7]={},u[7],tmp[7];
    int first=-1,last=-1,hits=0;
    double dt=.001/sub;
    for(int tick=0;tick<cut[j];tick++){
        if(tick==240)w.reset(x);
        auto a=w.at(tick);
        double control=tick<a.lag?0.:c[(tick-a.lag)/10];
        double peak=0.;
        for(int t=0;t<sub;t++){
           peak=max(peak,abs((a.kp*(x[5]-x[0])-a.kd*x[1])/a.kt));
           a.deriv(x,control,0,u);
           for(int k=0;k<7;k++)tmp[k]=x[k]+.5*dt*u[k];
           peak=max(peak,abs((a.kp*(tmp[5]-tmp[0])-a.kd*tmp[1])/a.kt));
           a.deriv(tmp,control,0,u);
           for(int k=0;k<7;k++)x[k]+=dt*u[k];
        }
        const bool equality=(peak>a.imax);
        int moment=max(0,tick-239);
        if(equality){
           if(first==-1)first=moment;
           last=moment;
           hits++;
        }
        double phase=moment>0?(moment-.5)/360.:0.;
        double ratio=min(a.imax,peak)/d[9];
        for(int h=0;h<m;h++){
           double bound=ratio/(1.+.32*phase*r[h]);
           low[h]=max(low[h],bound);
           if(equality)high[h]=min(high[h],bound);
        }
        if(tick%10==9){
           observations[(j*60+tick/10)*2]=x[0];observations[(j*60+tick/10)*2+1]=x[4];
        }
    }
    info[j*3]=first;info[j*3+1]=last;info[j*3+2]=hits;
 }
}
"""
@lru_cache(1)
def kernel():
    fun=ct.CDLL(str(b.compile_kernel(SRC,"sections"))).sections
    fun.argtypes=[ct.c_int]*3+[ct.c_void_p]*9;fun.restype=None
    return fun
def geometry(d,z,cmd,until,sub):
    n=len(z)
    check((cmd.shape,z.shape,d.shape)==((n,60),(n,16),(n,13)),"geometry")
    cuts=np.broadcast_to(np.array(until,dtype=np.int32),(n,)).copy()
    check(np.isin(cuts,360+np.arange(13)*20).all(),"cut")
    rates=np.ascontiguousarray(np.column_stack([np.broadcast_to(GRID,(n,len(GRID))),z[:,13]]),dtype=float)
    lo=np.full_like(rates,.5);hi=np.full_like(rates,1.5)
    obs=np.zeros((n,60,2));desc=np.empty((n,3))
    ptr=[np.ascontiguousarray(x,dtype=float) for x in (d,z,cmd)]+[cuts,rates,lo,hi,obs,desc]
    check(all(v.flags.c_contiguous for v in ptr),"CPU layout")
    kernel()(n,rates.shape[1],sub,*[v.ctypes.data for v in ptr])
    intercept=1+.5*z[:,2].astype(float)
    check((lo[:,-1]<=intercept+1.e-11).all() and (hi[:,-1]>=intercept-1.e-11).all(),"current world")
    rank=(desc[:,0]>=0).astype(int)+(desc[:,1]>desc[:,0])
    check(((hi[:,-1]-lo[:,-1]<1.e-10)|(rank==0)).all(),"finite clipping equation")
    return rates,lo,hi,rank,desc,obs
def envelope(lo,hi,rates):
    valid=lo<=hi+1.e-11
    factor=1.+.32*rates
    least=np.where(valid,lo*factor,np.inf).min(1)
    greatest=np.where(valid,hi*factor,-np.inf).max(1)
    hold=(hi[:,-1]-lo[:,-1])*factor[:,-1]
    check(((greatest-least)>=hold-1.e-11).all(),"nested geometry")
    return np.column_stack([least,greatest,np.maximum(hold,0.),valid[:,:-1].sum(1)])
def inputs(tag,i):
    d,true,ref,sd,eps,step,_=f.inputs(tag,i)
    with np.load(f.path(tag,i)) as s:
        np.testing.assert_array_equal(s["sig"],f.stamp(tag,i))
        est=s["estimate"].astype(float)
        cmd=ref.copy()
        cmd[:,36:]+=(np.array([0.,-1.,1.,-2.,2.])[s["actions"]]*step.astype('f')[:,None]).repeat(2,1)
        return d,true,est,cmd
def prove(d,z,cmd,end,sub,result):
    # Test all nonempty sampled sections at distinct interior points, and show invariance to future commands.
    rate,low,high,rank,info,ref=result
    r,c=np.nonzero(low<=high+1.e-11)
    cand=z[r].copy()
    cand[:,2]=2*(.37*low[r,c]+.63*high[r,c]-1.)
    cand[:,13]=rate[r,c]
    keep=(np.arange(60)[None,:]<end[r,None]//10)[:,:,None]
    history=geometry(d[r],cand,cmd[r],end[r],sub)[-1]
    diff=np.max(abs(history-ref[r])*keep)
    check(diff<1.e-9,"trajectory preservation")
    alt=cmd.copy();alt[np.arange(60)[None]>=end[:,None]//10]=33.
    altered=geometry(d,z,alt,end,sub)
    for x,y in zip(altered,result):np.testing.assert_array_equal(x,y)
    # Independent plant routine for sampled original prefixes.
    for cut in np.unique(end):
        idx=np.flatnonzero(end==cut)
        obs,_,_,future=b.run(d[idx],z[idx],cmd[idx],np.zeros((len(idx),1,24)),sub=sub,feedback=True)
        obs=np.concatenate([obs,future[:,0]],1)
        np.testing.assert_allclose(obs[:,:cut//10],ref[idx,:cut//10],atol=2.e-12,rtol=1.e-11)
    return np.array([len(cand),diff])
def sig(tag,i):return np.array([*f.src(),sha(Path(__file__)),sha(f.path(tag,i))])
def path(tag,i):return DIR/f"{tag}_{i:05d}.npz"
def run(job):
    tag,i=job
    dest=path(tag,i)
    if dest.exists():
        with np.load(dest) as q:np.testing.assert_array_equal(q["sig"],sig(tag,i))
        return
    d,true,est,cmd=inputs(tag,i)
    D=d.repeat(12,0);C=cmd.repeat(12,0).copy();n=len(d)
    end=360+np.tile(np.arange(12),n)*20
    C[np.arange(60)[None]>=end[:,None]//10]=0.
    res={}
    for key,z,sub in [("fit",est.reshape(-1,16),2),("hidden",true.repeat(12,0),4)]:
        elements=geometry(D,z,C,end,sub)
        grid,lo,hi,rank,details,obs=elements
        ext=envelope(lo,hi,grid)
        if i==0:res[key+"_test"]=prove(D,z,C,end,sub,elements)
        if key=="hidden":
            check((np.diff(rank.reshape(n,12),axis=1)>=0).all(),"identified dimension")
            check((np.diff((ext[:,1]-ext[:,0]).reshape(n,12),axis=1)<1.e-10).all(),"nested true histories")
        res[key+"_dim"]=rank.reshape(n,12).astype("u1")
        res[key+"_width"]=ext.reshape(n,12,4).astype("f")
        if key=="fit":
            res.update(floor=lo.reshape(n,12,-1).astype("f"),cap=hi.reshape(n,12,-1).astype("f"),
                       detail=details.reshape(n,12,3).astype("f"))
    save(dest,sig=sig(tag,i),**res)
def summary(tag):
    n=b.SPLITS["fit" if tag=="pair" else tag][1]
    tables={};evidence={}
    for key in ("fit","hidden"):
        a=[];x=[]
        for i in range(0,n,32):
            with np.load(path(tag,i)) as q:
                np.testing.assert_array_equal(q["sig"],sig(tag,i))
                a.append(q[key+"_dim"]);x.append(q[key+"_width"])
                if not i:evidence[key]=q[key+"_test"].tolist()
        rank=np.concatenate(a)
        extent=np.concatenate(x).astype(float)
        if tag=="pair":rank=rank[::2];extent=extent[::2]
        if key=="fit":est=rank
        else:truth=rank
        width=extent[:,:,1]-extent[:,:,0]
        table=dict(cuts=[np.bincount(y,minlength=3).tolist() for y in rank.T],terminal_span=width.mean(0).tolist(),
            old_span=extent[:,:,2].mean(0).tolist(),wider=((width-extent[:,:,2])>.05).sum(0).tolist(),
            concealed=((extent[:,:,2]<1e-6)&(width>.1)).sum(0).tolist(),
            time_reversal=(np.diff(rank.astype(int),axis=1)<0).sum(0).tolist())
        if tag!="pair":table.update(span_by_case=width.reshape(-1,6,12).mean(0).tolist())
        tables[key]=table
        print(tag,key,table["cuts"][0],table["cuts"][-1],np.round(width.mean(0)[[0,6,11]],4),
              np.round(extent[:,:,2].mean(0)[[0,6,11]],4),table["concealed"][0],sum(table["time_reversal"]),flush=True)
    matrices=[np.bincount(a*3+b0,minlength=9).reshape(3,3).tolist()for a,b0 in zip(truth.T,est.T)]
    report("b3_geometry_"+tag,root=b.SPLITS["fit" if tag=="pair" else tag][0],parents=n,proof=evidence,
           regimes=tables,hidden_vs_fit=matrices,rates=GRID.tolist(),code=[*f.src(),sha(Path(__file__))])
if __name__=="__main__":
    verify();kernel();b.function()
    tags=sys.argv[1:];check(all(tag in ("pair","dev","cal")for tag in tags),"development")
    jobs=[(k,i)for k in tags for i in range(0,b.SPLITS["fit" if k=="pair" else k][1],32)]
    tic=time.monotonic()
    with ProcessPoolExecutor(int(os.getenv("AS_WORKERS",15))) as pool:
        for i,_ in enumerate(pool.map(run,jobs)):
            if i%32==0:print(i,len(jobs),round(time.monotonic()-tic,1),flush=True)
    for tag in tags:summary(tag)
