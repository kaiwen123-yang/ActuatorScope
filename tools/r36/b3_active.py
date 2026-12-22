"""Probe design inside the 120 ms recovery window. Score information about subsequent *action effects*
before receiving any response to the probe. The true mechanism and the future measurements are evaluation only."""
from common import *
import b2_plant as b,b2_inverse as inv,b2_data as data,b2_valuebase as vb
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
import ctypes as ct,sys
DIR=b.HOME/"recovery"
DIR.mkdir(exist_ok=True)
AXES=np.array([0,1,2,3,4,5,15])
NAMES=("passive","damping","volume","action","wrong","unguarded")
SRC=b.SRC.split('extern "C"')[0]+r"""
extern "C" void trial(int n,int worlds,int options,int sub,double* par,double* z,double* c,double* active,
                       double* measurement,double* load,double* final){
  for(int i=0;i<n;i++){
    for(int j=0;j<worlds;j++){
      int w=i*worlds+j;
      World model(par+i*13,z+16*w,false);
      auto ref=c+60*i;
      State common;
      for(int t=0;t<120;t++){
         auto p=model.at(t);int r=t-p.lag;
         common.ms(p,r<0?0.:ref[r/10],0,t,sub);
      }
      for(int k=0;k<options;k++){
         auto offer=active+(i*options+k)*12;
         State sim=common;
         int row=w*options+k;
         for(int t=120;t<240;t++){
           auto p=model.at(t);int r=t-p.lag;
           sim.ms(p,r<120?ref[r/10]:offer[(r-120)/10],0,t,sub);
           if(t%10==9){
              auto o=measurement+24*row+2*((t-120)/10);
              o[0]=sim.x[0];o[1]=sim.x[4];
           }
         }
         sim.all.set(load+5*row,240.);
         copy(sim.x,sim.x+7,final+7*row);
      }
    }
  }
}
"""
@lru_cache(1)
def kernel():
    fn=ct.CDLL(str(b.compile_kernel(SRC,"recovery"))).trial
    fn.argtypes=[ct.c_int]*4+[ct.c_void_p]*7;fn.restype=None
    return fn
def response(d,z,c,offers,sub=2):
    n,w,h=z.shape;j=offers.shape[1]
    check(d.shape==(n,13)and h==16 and offers.shape==(n,j,12)and c.shape==(n,60),"recovery")
    inputs=[np.ascontiguousarray(x,dtype=float) for x in (d,z,c,offers)]
    output=[np.empty((n,w,j,*a))for a in ((12,2),(5,),(7,))]
    kernel()(n,w,j,sub,*[a.ctypes.data for a in inputs+output])
    check(all(np.isfinite(x).all()for x in output),"recovery simulation")
    return output
def controls(x):
    # Align with each predicted terminal position / velocity. Last two packets command the original rest target.
    n=len(x)
    tau=np.arange(12)/10.
    f0=np.square(np.cos(.5*np.pi*np.minimum(tau,1.)))
    f0[10:]=0.
    f1=f0*tau
    u=x[:,0:1];w=x[:,1:2]
    a=np.clip(np.sqrt(u**2+(.022*w)**2),.0008,.04)
    s=np.sign(u+.01*w)
    s=np.where(s==0,1.,s)
    out=[np.zeros((n,12))]
    for scale in (.15,.35,.6,.85,1.1):
        for t in (0.,.018,.04):
            out.append(scale*(u*f0+w*t*f1))
    for tau0 in (.012,.024,.045):
        for beta in (-.6,-.25,.25,.6,1.):
            out.append(beta*a*s*np.exp(-np.arange(12)[None]*.01/tau0)*f0)
    for freq in (1.,2.,3.):
        for beta in (-.6,-.2,.2,.6):
            out.append(beta*a*s*np.sin(np.pi*tau*freq)*f0)
    menu=np.clip(np.stack(out,1),-.04,.04)
    check((menu[:,:,10:]==0.).all(),"common terminal command")
    return menu
def hypotheses(d,c,h,sd):
    # This segment is before reset, payload or rate changes. The static fit leaves those coordinates at zero.
    est=inv.fit(d,c,h,sd,iters=8,static=True)
    center=est["z8"]
    cov=est["cov"][:,AXES][:,:,AXES]
    chol=np.linalg.cholesky(cov).transpose(0,2,1)
    cloud=np.repeat(center[:,None],17,1)
    cloud[:,1:8,AXES]+=1.5*chol
    cloud[:,8:15,AXES]-=1.5*chol
    cloud[:,15,2]=-.95;cloud[:,16,2]=.95
    return np.clip(cloud,-1,1),est["x"]
def objective(d,z,c,step):
    # Future *planned* reference is known, but evaluation follows a common passive continuation.
    n,w,_=z.shape
    m=np.zeros((n,5,24))
    m[:,:,:2]=step[:,None,None]*np.array([0.,-1.,1.,-2.,2.])[None,:,None]
    _,_,pay,_=b.run(d.repeat(w,0),z.reshape(-1,16),c.repeat(w,0),m.repeat(w,0))
    y=pay.reshape(n,w,5,14)[...,vb.IDX]
    y=(y-y[:,:,:1])/vb.UNIT
    return (y-y.mean(1,keepdims=True)).reshape(n,w,-1)
def information(h,sd,y):
    # Innovation covariance with isotropic whitened sensor noise, evaluated in 17-world space.
    n,w,p,L,_=h.shape
    std=np.sqrt(sd**2+b.QUANT**2/12.)
    h=((h-h.mean(1,keepdims=True))/std[:,None,None,None,:]).transpose(0,2,1,3,4).reshape(n,p,w,-1)
    mat=(h@h.swapaxes(-1,-2))/w+np.eye(w)
    sgn,log=np.linalg.slogdet(mat)
    check((sgn>0).all(),"covariance")
    residual=np.linalg.inv(mat)
    def conditional(x):return (residual*(x@x.transpose(0,2,1))[:,None]).sum((2,3))/w
    return log,conditional(y),conditional(np.roll(y,6,axis=1))
def plan(d,c,h,sd,step):
    check(h.shape==(len(d),12,2)and not c[:,12:24].any(),"only initial observations and passive public target")
    z,x=hypotheses(d,c,h,sd)
    menu=controls(x)
    sensor,burden,end=response(d,z,c,menu)
    budget=(burden[:,:,:,:4]-burden[:,:,:1,:4]<=1.e-10).all((1,3))
    # Every physical comparison shares the complete action menu, remaining time, and uncertainty hypotheses.
    nominal=objective(d,z,c,step)
    info,loss,wrong=information(sensor,sd,nominal)
    efforts=(burden[:,:,:,[1,3]]**2).mean(1)
    energy=(efforts/np.maximum(efforts[:,:1],1.e-10)).sum(2)
    best=lambda val:np.where(budget,val,np.inf).argmin(1)
    picked=np.stack([np.zeros(len(d),int),best(energy),best(-info),best(loss),best(wrong),loss.argmin(1)],1)
    ix=np.arange(len(d))[:,None]
    check(budget[ix,picked[:,:-1]].all(),"budget")
    return dict(command=menu[ix,picked],picked=picked,available=budget.sum(1),volume=info[ix,picked],
          conditional=loss[ix,picked],predicted=burden.mean(1)[ix,picked],nominal=energy[ix,picked],
          n_options=np.array(menu.shape[1]))
def src():return [*inv.source(),sha(Path(vb.__file__)),sha(Path(__file__))]
def sig(tag,i):return [*src(),sha(data.data_path(tag,i))]
def path(tag,i):return DIR/f"{tag}_{i:05d}.npz"
def block(job):
    tag,i=job
    target=path(tag,i)
    if target.exists():
        with np.load(target) as q:np.testing.assert_array_equal(q['sig'],sig(tag,i))
        return
    row=data.readpath(data.data_path(tag,i))
    ids=np.arange(6)*data.N
    # Only the known stream/latch flag may influence the design under a shared prehistory.
    part=ids[[0,5]]
    flat=lambda k:row[k][:,part].reshape(64,-1)
    d=flat("d");c=flat("c")
    h=row["h"][:,part,:12].reshape(64,12,2)
    sd=row["sd"].repeat(2,0)
    for held in ids:
        np.testing.assert_array_equal(row["h"][:,held,:12],h[::2])
    result=plan(d,c,h,sd,row["step"].repeat(2))
    # Evaluation starts only now. All post-120 sensor realizations are withheld from plan().
    z=flat("z")
    H,B,X=response(d,z[:,None],c,result["command"],4)
    if not i:
        n=len(NAMES)
        target_cmd=c.repeat(n,0)
        target_cmd[:,12:24]=result["command"].reshape(-1,12)
        y,x,_,_=b.run(d.repeat(n,0),z.repeat(n,0),target_cmd,sub=4,ticks=240)
        np.testing.assert_allclose(y[:,12:],H.reshape(-1,12,2),atol=2.e-12)
        np.testing.assert_allclose(x[:,:7],X.reshape(-1,7),atol=2.e-12)
        np.testing.assert_allclose(x[:,7:],B.reshape(-1,5),atol=2.e-12)
    save(target,sig=np.array(sig(tag,i)),**result,actual=B[:,0],state=X[:,0])
def summary(tag):
    n=b.SPLITS[tag][1]
    values=[]
    for i in range(0,n,32):
        with np.load(path(tag,i)) as q:
            np.testing.assert_array_equal(q["sig"],sig(tag,i))
            values.append({k:q[k]for k in q if k not in ("sig","n_options","command")})
            width=int(q["n_options"])
    rows={k:np.concatenate([s[k]for s in values])for k in values[0]}
    stats={}
    for i,group in enumerate(("latched","stream")):
        a={k:u[i::2]for k,u in rows.items()}
        tests={}
        for j,name in enumerate(NAMES):
            burden=a["actual"][:,j,:4]-a["actual"][:,0,:4]
            more=(burden>1.e-10).any(-1)
            active=a["picked"][:,j]!=0
            cost=a["conditional"][:,j]-a["conditional"][:,0]
            volume=a["volume"][:,j]-a["volume"][:,0]
            tests[name]=dict(changed=int(active.sum()),higher=int(more.sum()),by_metric=(burden>1.e-10).sum(0).tolist(),
                delta=burden.mean(0).tolist(),extra_logdet=float(volume.mean()),conditional_delta=float(cost.mean()),
                residual_angle=float(abs(a["state"][:,j,2]).mean()*1000),
                residual_speed=float(abs(a["state"][:,j,3]).mean()),worst=burden.max(0).tolist())
            print(tag,group,name,int(active.sum()),int(more.sum()),np.round(burden.mean(0),7),round(cost.mean(),6),flush=True)
        stats[group]=dict(tests=tests,available=stats_count(a["available"]))
    report("b3_recovery_"+tag,root=b.SPLITS[tag][0],parents=n,controls=width,diagnostics=stats,code=src())
def stats_count(a):return np.percentile(a,[0,25,50,75,100]).tolist()
if __name__=="__main__":
    verify();kernel();b.function()
    tags=sys.argv[1:]
    check(all(k in ("dev","cal","pilot")for k in tags),"development")
    jobs=[(k,i)for k in tags for i in range(0,b.SPLITS[k][1],32)]
    with ProcessPoolExecutor(int(os.getenv("AS_WORKERS",15)))as pool:
        for i,_ in enumerate(pool.map(block,jobs)):
            if i%8==0:print("recovery",i,len(jobs),flush=True)
    for tag in tags:summary(tag)
