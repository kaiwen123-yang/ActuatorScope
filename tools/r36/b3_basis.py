"""Conditional sensor and control interventions in a continuous level/rate family.
The estimator sees sensor predictions and commands already executed. Prospective five-way task
effects and teacher outcomes are separate training-only views. All changes are under the same prefix."""
from common import *
import b3_geometry as geom,b2_fork as f,b2_plant as b,b2_valuebase as v,b2_inverse as inv
import ctypes as ct,sys
from functools import lru_cache
from concurrent.futures import ProcessPoolExecutor
DIR=b.HOME/"section_evidence"
DIR.mkdir(exist_ok=True)
# Widths of bins in the original prior, including an atom at zero drift.
NS=5;NL=12;W=NS*NL
RATES=np.array([-.805,-.415,0.,.415,.805])
LEVELS=(np.arange(NL)+.5)/NL*2.-1.
GRID=np.stack([np.tile(LEVELS,NS),np.repeat(RATES,NL)],1)
NUISANCE=np.array([j for j in range(16)if j not in (2,13)])
EPS=.018
UNITS=v.UNIT
SRC=b.SRC.split('extern "C"')[0]+r"""
extern "C" void branches(int n,int words,int effects,int sub,double* d,double* zs,double* ref,
     double* previous,double* step,int* cuts,double* obs,double* response,double* detail){
  const double mult[5]={0.,-1.,1.,-2.,2.};
  for(int i=0;i<n;i++){
    auto nom=d+i*13;
    auto plan=ref+i*60;
    auto applied=previous+i*12;
    int cut=cuts[i];
    for(int j=0;j<words;j++){
      int idx=i*words+j;
      World w(nom,zs+idx*16,nom[12]>.5);
      State state;
      int recent=0;
      double last=-1.;
      for(int t=0;t<cut;t++){
        if(t==240)w.reset(state.x);
        auto p=w.at(t);
        int prev=t-p.lag;
        double u=prev<0?0.:plan[prev/10]+(prev<360?0.:applied[(prev-360)/20]);
        double was=state.all.sat;
        state.ms(p,u,plan[t/10],t,sub);
        if(state.all.sat>was){
            last=t;
            recent+=t>=cut-20;
        }
        if(t%10==9){
           int loc=(idx*60+t/10)*2;
           obs[loc]=state.x[0];obs[loc+1]=state.x[4];
        }
      }
      detail[3*idx]=state.all.sat;detail[3*idx+1]=recent;detail[3*idx+2]=last<0?0:1.+(cut-last);
      if(j>=effects)continue;
      for(int h=0;h<5;h++){
        State future=state;
        for(int t=cut;t<600;t++){
           auto p=w.at(t);
           int prev=t-p.lag;
           double add=prev<cut?(prev<360?0.:applied[(prev-360)/20]):(prev<cut+20?step[i]*mult[h]:0.);
           future.ms(p,plan[prev/10]+add,plan[t/10],t,sub);
        }
        future.fill(response+((i*effects+j)*5+h)*14);
      }
    }
  }
}
"""
@lru_cache(1)
def engine():
    fn=ct.CDLL(str(b.compile_kernel(SRC,"intervene"))).branches
    fn.argtypes=[ct.c_int]*4+[ct.c_void_p]*9;fn.restype=None
    return fn
def simulate(d,z,ref,actions,step,end,effects,sub):
    n,w,D=z.shape
    check(0<=effects<=w and D==16 and d.shape==(n,13) and actions.shape==(n,12) and step.shape==(n,),"scope")
    check((end.shape==(n,)) and np.isin(end,360+np.arange(12)*20).all(),"time")
    buf=[np.ascontiguousarray(x,dtype=float)for x in (d,z,ref,actions,step)]
    buf.append(np.ascontiguousarray(end,dtype=np.int32))
    raw=np.zeros((n,w,60,2));cost=np.empty((n,effects,5,14));info=np.empty((n,w,3))
    ptr=buf+[raw,cost,info];check(all(x.flags.c_contiguous for x in ptr),"ABI")
    engine()(n,w,effects,sub,*[q.ctypes.data for q in ptr])
    return raw,cost,info
def worlds(z):
    n=len(z)
    pts=np.broadcast_to(z[:,None],(n,W+1+len(NUISANCE)*2,16)).copy()
    pts[:,:W,2]=GRID[None,:,0];pts[:,:W,13]=GRID[None,:,1]
    j=np.eye(16)[NUISANCE]*EPS
    pts[:,W+1:]+=np.concatenate([j,-j])[None]
    return pts
def evidence(d,z,raw,report,info,sd,end):
    n=len(d)
    coord=np.arange(60)[None];cut=end[:,None]//10
    seen=coord<cut
    dev=np.sqrt(sd**2+b.QUANT**2/12.)
    s=dev[:,None,None]
    base=raw[:,W]
    e=np.where(seen[...,None],report-base,0.)/dev[:,None]
    change=(raw[:,:W]-base[:,None])/s
    y=change.reshape(n,W,120)
    # Partial out locally identifiable directions other than the saturation level and slope.
    dim=len(NUISANCE)
    j=(raw[:,W+1:W+1+dim]-raw[:,W+1+dim:])/(2*EPS)/s
    J=j.reshape(n,dim,120)
    r=e.reshape(n,120)
    weight=5./(4+r*r)
    Jw=J*weight[:,None]
    prec=inv.prior(d)[:,NUISANCE]
    H=Jw@J.transpose(0,2,1)+np.eye(dim)[None]*prec[:,None]
    loc=(r[:,None]-y)
    rhs=loc@Jw.transpose(0,2,1)-z[:,None,NUISANCE]*prec[:,None]
    delta=np.linalg.solve(H,rhs.transpose(0,2,1)).transpose(0,2,1)
    proj=loc-delta@J
    weighted=lambda x:(x*x*weight[:,None]).sum(-1)
    rawloss=weighted(loc)
    prof=weighted(proj)+((z[:,None,NUISANCE]+delta)**2*prec[:,None]).sum(-1)
    dnorm=np.sqrt(((delta**2)*prec[:,None]).sum(2))
    masks=np.stack([np.broadcast_to(a,seen.shape)&seen for a in
        [coord<12,(coord>=12)&(coord<24),(coord>=24)&(coord<36),
         (coord>=36)&(coord<cut-2),(coord>=36)&(coord>=cut-2)]],-1)
    np.testing.assert_array_equal(masks.sum(-1),seen.astype(int))
    def reduce(x):
        return (x.transpose(0,1,3,2).reshape(n,-1,60)@masks.astype(float)).reshape(n,W,10)
    signed=reduce(change*e[:,None])
    variance=reduce(change*change)
    zcost=reduce(proj.reshape(n,W,60,2)**2)
    diff=lambda loss:loss-loss.min(-1,keepdims=True)
    x=np.concatenate([np.arcsinh(signed),np.log1p(variance),np.log1p(zcost),np.log1p(info[:,:W]),
                     np.log1p(np.stack([diff(rawloss),diff(prof),dnorm,prof,rawloss],-1))],2)
    return dict(sensor=x.astype('f2'),fit_error=np.arcsinh(e).astype('f2'),profile=diff(prof).astype('f'),
                direct=diff(rawloss).astype('f'))
def blank(tag,i):
    d,true,ref,sd,eps,step,_=f.inputs(tag,i)
    with np.load(f.path(tag,i)) as q:
        np.testing.assert_array_equal(q["sig"],f.stamp(tag,i))
        hist=q["measured"]
        fit=q["estimate"].astype(float)
        step=step.astype("f").astype(float)
        moves=np.array([0.,-1.,1.,-2.,2.])[q["actions"]]*step[:,None]
        teacher=q["open"].astype(float)
    repeat=lambda a:a.repeat(12,0)
    return (repeat(d),fit.reshape(-1,16),repeat(ref),repeat(moves),repeat(step),np.tile(360+np.arange(12)*20,len(d)),
            repeat(sd),repeat(hist),repeat(true),teacher.reshape(-1,5,14))
def part(d,z,ref,moves,step,end,sd,hist):
    candidates=worlds(z)
    raw,cost,info=simulate(d,candidates,ref,moves,step,end,W+1,2)
    result=evidence(d,z,raw,hist,info,sd,end)
    return result,cost
def src():return [*f.src(),sha(Path(geom.__file__)),sha(Path(v.__file__)),sha(Path(__file__))]
def stamp(tag,i):return np.array([*src(),sha(f.path(tag,i)),sha(geom.path(tag,i))])
def path(tag,i):return DIR/f"{tag}_{i:05d}.npz"
def mask_test(arguments):
    altered=[x.copy()for x in arguments]
    end=altered[5]
    altered[2][np.arange(60)[None]>=end[:,None]//10]=-.15
    altered[3][np.arange(12)[None]>=(end[:,None]-360)//20]=.04
    altered[7][np.arange(60)[None]>=end[:,None]//10]=np.nan
    old,x=part(*arguments)
    now,y=part(*altered)
    for k in old:np.testing.assert_array_equal(old[k],now[k])
    check(abs(x-y).max()>1.e-5,"control target should depend on plan")
def blind(d,z,ref,moves,step,end,sd,hist):
    out=[];price=[]
    for l in range(0,len(z),96):
        sl=slice(l,l+96)
        row,x=part(*[v[sl]for v in (d,z,ref,moves,step,end,sd,hist)])
        out.append(row);price.append(x)
    return {k:np.concatenate([v[k]for v in out])for k in out[0]},np.concatenate(price)
def block(job):
    tag,i=job;dest=path(tag,i)
    if dest.exists():
        with np.load(dest) as h:np.testing.assert_array_equal(h["sig"],stamp(tag,i))
        return
    values=blank(tag,i)
    d,z,ref,moves,step,end,sd,hist,true,reference=values
    if i==0:mask_test(tuple(a[:24]for a in values[:8]))
    pred,actions=blind(*values[:8])
    difference=abs(actions[:,W]-reference).max((0,1))
    check(difference[0]<.005 and difference[1]<.0005,"action branch")
    obs,teacher,details=simulate(d,true[:,None],ref,moves,step,end,1,4)
    if i==0:
        # Independent full simulator confirms all five forced interventions, including delayed past commands.
        n=48;mult=np.array([0.,-1.,1.,-2.,2.])
        tick=np.arange(12)[None,None];cut=(end[:n,None,None]-360)//20
        m=np.where(tick<cut,moves[:n,None],np.where(tick==cut,step[:n,None,None]*mult[None,:,None],0.))
        h,_,target,fb=b.run(d[:n],true[:n],ref[:n],m.repeat(2,2),sub=4,feedback=True)
        np.testing.assert_allclose(target,teacher[:n,0],rtol=1e-10,atol=1.e-8)
        full=np.concatenate([h,fb[:,0]],1)
        used=np.arange(60)[None,:]<end[:n,None]//10
        np.testing.assert_allclose(obs[:n,0][used],full[used],rtol=1e-10,atol=1.e-10)
    relative=lambda x: (x[...,v.IDX]-x[:,:,:1,v.IDX])/UNITS
    pred.update(effect=relative(actions).astype('f2'),target=relative(teacher)[:,0].astype('f'))
    check(all(np.isfinite(a).all()for a in pred.values()),"finite inputs")
    save(dest,sig=stamp(tag,i),check_error=difference,**{k:q.reshape(-1,12,*q.shape[1:]) for k,q in pred.items()})
def main(tags):
    verify();engine();b.function()
    check(all(tag in ("dev","cal","pair")for tag in tags),"development only")
    jobs=[(k,i)for k in tags for i in range(0,b.SPLITS["fit" if k=="pair" else k][1],32)]
    tic=time.monotonic()
    with ProcessPoolExecutor(int(os.getenv("AS_WORKERS",16))) as pool:
        for i,_ in enumerate(pool.map(block,jobs)):
            if i%8==0:print(i,len(jobs),round(time.monotonic()-tic,1),flush=True)
    print("done",len(jobs),round(time.monotonic()-tic,1))
if __name__=="__main__":main(sys.argv[1:])
