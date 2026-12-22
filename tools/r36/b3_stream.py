"""Streaming likelihood features: visible command prefix and received messages only.
The controller has no access to hypothetical labels, hidden trajectories or episode ids."""
from common import *
import b3_field as m,b3_basis as basis,b3_frontier as cap,b2_plant as b,b2_fork as f
import torch as t,ctypes as ct,fcntl,subprocess,sys
from functools import lru_cache
def source():
    code=f.code().split("__global__ void truth_step")[0]
    return code+r"""
__global__ void records(int n,int w,int cut,const double* nom,const double* z,const double* c,
                        double* obs,double* info,double* mirror){
  int id=blockIdx.x*blockDim.x+threadIdx.x;if(id>=n*w)return;
  int row=id/w;
  auto d=nom+row*13;
  World model(d,z+id*16,d[12]>.5);
  auto cmd=c+row*60;
  State h;int latest=-1,recent=0;
  int first=-1,last=-1,hits=0;
  for(int k=0;k<cut;k++){
      if(k==240)model.reset(h.x);
      auto a=model.at(k);
      double u=k<a.lag?0.:cmd[(k-a.lag)/10];
      double peak=0.;
      for(int q=0;q<2;q++){
          double tmp[7],y[7];
          a.deriv(h.x,u,0,y);
          for(int j=0;j<7;j++)tmp[j]=h.x[j]+.00025*y[j];
          peak=fmax(peak,fabs((a.kp*(h.x[5]-h.x[0])-a.kd*h.x[1])/a.kt));
          peak=fmax(peak,fabs((a.kp*(tmp[5]-tmp[0])-a.kd*tmp[1])/a.kt));
          a.deriv(tmp,u,0,y);
          for(int j=0;j<7;j++)h.x[j]+=.0005*y[j];
      }
      if(peak>a.imax){
          if(first<0)first=k<240?0:k-239;
          last=k<240?0:k-239;
          hits++;
      }
      double prev=h.all.sat;
      h.all.add(a,h.x);
      if(h.all.sat>prev){
          recent+=(k>=cut-20);
          latest=k;
      }
      if(k%10==9){
         int idx=(id*60+k/10)*2;
         obs[idx]=h.x[0];obs[idx+1]=h.x[4];
      }
  }
  info[id*3]=h.all.sat;info[id*3+1]=recent;info[id*3+2]=latest<0?0:1.+(cut-latest);
  if(id%w==60){
      for(int k=0;k<7;k++)mirror[row*10+k]=h.x[k];
      mirror[row*10+7]=first;mirror[row*10+8]=last;mirror[row*10+9]=hits;
  }
}
extern "C" int history(int n,int w,int end,const double* d,const double* z,const double* c,
                      double* obs,double* info,double* mirror,cudaStream_t stream){
   records<<<(n*w+127)/128,128,0,stream>>>(n,w,end,d,z,c,obs,info,mirror);
   return (int)cudaGetLastError();
}
"""
@lru_cache(1)
def kernel():
    arch="".join(map(str,t.cuda.get_device_capability()))
    code=source()
    lib=b.HOME/("sensor_"+arch+"_"+hashlib.sha256(code.encode()).hexdigest()[:16]+".so")
    with open(b.HOME/"compile.lock","a")as stream:
        fcntl.flock(stream,fcntl.LOCK_EX)
        if not lib.exists():
            tmp=lib.with_suffix(f".{os.getpid()}.part");cu=lib.with_suffix(".cu");cu.write_text(code)
            subprocess.run([os.getenv("NVCC","/usr/local/cuda/bin/nvcc"),"-std=c++17","-O3","--fmad=false",
                "-arch=sm_"+arch,"--shared","-Xcompiler","-fPIC",str(cu),"-o",str(tmp)],check=True)
            tmp.replace(lib)
    fn=ct.CDLL(str(lib)).history
    fn.argtypes=[ct.c_int]*3+[ct.c_void_p]*7;fn.restype=ct.c_int
    return fn
def make(z):
    pts=z[:,None].expand(-1,89,-1).clone().contiguous()
    grid=z.new_tensor(basis.GRID)
    pts[:,:60,2]=grid[None,:,0];pts[:,:60,13]=grid[None,:,1]
    mat=z.new_tensor(np.eye(16)[basis.NUISANCE])*basis.EPS
    pts[:,61:75]+=mat[None];pts[:,75:89]-=mat[None]
    return pts
def physical(d,z,c,cut):
    n=len(d)
    pts=make(z)
    raw=d.new_zeros(n,89,60,2);stats=d.new_empty(n,89,3);marker=d.new_empty(n,10)
    check(d.shape==(n,13)and c.shape==(n,60)and z.shape==(n,16) and cut in range(360,600,20),"sensor api")
    args=[d,pts,c,raw,stats,marker]
    check(all(x.is_cuda and x.is_contiguous() and x.dtype==t.float64 for x in args),"layout")
    v=kernel()(n,89,cut,*[x.data_ptr()for x in args],t.cuda.current_stream().cuda_stream)
    check(v==0,"cuda")
    return raw,stats,marker
def features(d,z,raw,y,info,sd,k):
    n=len(d);end=36+2*k
    dev=(sd.square()+d.new_tensor(b.QUANT).square()/12).sqrt()
    e=d.new_zeros(n,60,2)
    e[:,:end]=(y-raw[:,60,:end])/dev[:,None]
    change=(raw[:,:60]-raw[:,60:61])/dev[:,None,None]
    J=((raw[:,61:75]-raw[:,75:])/(2*basis.EPS)/dev[:,None,None]).flatten(2)
    r=e.flatten(1)
    w=5./(4.+r.square())
    Jw=J*w[:,None]
    prior=d.new_tensor([3.]*6+[7.]*5+[5.]*4+[3.])[None].repeat(n,1)
    prior[:,6:11]=t.where(d[:,12:13]>.5,1.e7,7.)
    index=t.as_tensor(basis.NUISANCE,device=z.device)
    prec=prior[:,index]
    H=Jw@J.transpose(1,2)+t.diag_embed(prec)
    loc=r[:,None]-change.flatten(2)
    x=z[:,index]
    rhs=loc@Jw.transpose(1,2)-(x*prec)[:,None]
    delta=t.linalg.solve_ex(H,rhs.transpose(1,2)).result.transpose(1,2)
    projected=loc-delta@J
    rawloss=(loc.square()*w[:,None]).sum(2)
    prof=(projected.square()*w[:,None]).sum(2)+((x[:,None]+delta).square()*prec[:,None]).sum(2)
    norm=(delta.square()*prec[:,None]).sum(2).sqrt()
    tau=t.arange(60,device=z.device)
    mask=t.stack([tau<12,(tau>=12)&(tau<24),(tau>=24)&(tau<36),
         (tau>=36)&(tau<end-2),(tau>=36)&(tau>=end-2)&(tau<end)],1).to(z.dtype)
    def reduce(x):return (x.transpose(2,3).reshape(-1,60)@mask).reshape(n,60,10)
    center=lambda a:a-a.amin(1,keepdim=True)
    h=t.cat([reduce(change*e[:,None]).asinh(),reduce(change.square()).log1p(),reduce(projected.reshape(n,60,60,2).square()).log1p(),
             info[:,:60].log1p(),t.stack([center(rawloss),center(prof),norm,prof,rawloss],2).log1p()],2)
    return h.half().float(),e[:,end-1].asinh().half().float(),center(prof).float(),center(rawloss).float()
def streaming(d,z,c,y,sd,k):
    check(y.shape==(len(z),36+2*k,2),"visible time")
    d,z,c,y,sd=[v.double().contiguous() for v in (d,z,c,y,sd)]
    raw,info,mirror=physical(d,z,c,360+20*k)
    h,e,pr,di=features(d,z,raw,y,info,sd,k)
    event=t.cat([d/d.new_tensor([.0012,.006,125.,.28,.65,22.,.18,1100.,240.,2.5,.08,3.,1.]),
                 sd/d.new_tensor([.001,.03]),z,mirror/d.new_tensor([.06,1.,.06,1.,1.,.06,1.,360.,360.,40.]),e],1)
    return event.float(),h,pr,di
def trace(c,y):
    n,end,_=y.shape
    current=c[:,:end].contiguous()
    dy=t.diff(y,dim=1,prepend=y[:,:1]);dc=t.diff(current,dim=1,prepend=current[:,:1])
    history=y.new_zeros(n,60,8)
    history[:,:end]=t.cat([y/y.new_tensor([.07,1.]),dy/y.new_tensor([.012,.25]),current[...,None]/.07,
        dc[...,None]/.04,(current-y[...,0])[...,None]/.03,y[...,1:2].abs()],2)
    return history
class Track:
    def __init__(self):self.time=0
    def add(self,ctx,z,k):
        check(self.time==k and set(ctx)=={"d","y","sd","step","reference","c"},"one real prefix")
        if k==0:
            self.events=z.new_zeros(len(z),12,43)
            self.sensors=z.new_zeros(len(z),12,60,38)
        event,y,pr,di=streaming(ctx["d"],z,ctx["c"],ctx["y"],ctx["sd"],k)
        self.events[:,k]=event
        self.sensors[:,k]=y
        self.time+=1
        return (trace(ctx["c"],ctx["y"]),self.events,self.sensors,ctx["d"][:,12]),pr,di
def src():return [*m.source(),sha(Path(__file__))]
@t.inference_mode()
def test():
    verify();m.base.old.setup(4101,.12)
    inputs=f.inputs("dev",0)
    d,_,ref,sd,_,step,_=inputs
    obs,private,z=f.state(inputs)
    track=Track()
    x=m.base.take(m.dataset("dev",smoke=True),slice(None))
    net=m.ready('joint',4101)
    forecasts=net(*x[:4])
    with np.load(basis.path("dev",0)) as v:
        profile=t.as_tensor(v['profile'],device="cuda")
        direct=t.as_tensor(v['direct'],device="cuda")
    masks=[]
    # Check exact double-precision sensor construction against the CPU offline engine.
    cmd=ref.copy()
    for k in range(12):
        z,a,_,_=f.control(obs,z,k)
        e,s,p,q=streaming(f.double(d),z,f.double(cmd),obs["y"],f.double(sd),k)
        t.testing.assert_close(s,x[2][:,k],atol=.002,rtol=.001)
        t.testing.assert_close(e,x[1][:,k],atol=.0002,rtol=.0002)
        t.testing.assert_close(p,profile[:,k],atol=.001,rtol=.0001)
        t.testing.assert_close(q,direct[:,k],atol=.001,rtol=.0001)
        parts,pr,di=track.add(obs,z,k)
        online=net(*parts)
        change=abs(online[0][:,k]-forecasts[0][:,k])
        masks.append(float(change.max()))
        t.testing.assert_close(parts[0][:,:36+2*k],x[0][:,:36+2*k],rtol=1.e-5,atol=.00001)
        altered=obs["c"].clone();altered[:,36+2*k:]=-.097
        alt=streaming(obs["d"],z,altered,obs["y"],obs["sd"],k)
        for one,two in zip(alt,(parts[1][:,k],parts[2][:,k],pr,di)):
            t.testing.assert_close(one,two,atol=0.,rtol=0.)
        shift=obs["step"]*z.new_tensor([0.,-1.,1.,-2.,2.])[a]
        cmd[:,36+2*k:38+2*k]+=shift.double().cpu().numpy()[:,None]
        f.apply(obs,private,k,shift)
        print("cut",k,float(change.max()),float(change.mean()),flush=True)
    check(max(masks)<.01,"live and offline precision")
    print("stream checks passed")
if __name__=="__main__":test()
