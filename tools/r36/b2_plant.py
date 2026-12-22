"""AS-R36ABC2: continuous uncertain joint, matched histories and intervention branches."""
from common import *
import abc_plant as old
import ctypes as ct
import subprocess,sys
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache

HOME=RUN/"b2"
HOME.mkdir(exist_ok=True)
FAMILY=("reset","partial","payload","drift","mixed","stream")
PROBES=("passive","spread","pulse","smooth")
FIELDS=("q_rms_mrad","i_peak","i_rms","s_peak","s_rms","clip_fraction",
        "total_i_peak","total_i_rms","total_s_peak","total_s_rms","total_clip",
        "q_abs_mrad","terminal_mrad","final_speed")
LATENT=("inertia","drive","limit","stiffness","damping","friction","rest_angle","rest_strain",
        "v","w","bristle","jump","drive_rate","limit_rate","damping_rate","bias")
QUANT=np.array([.001,.02])
SIGMA=np.array([.0008,.028])
GRID=np.array([[i,j] for i in (0,-1,1,-2,2) for j in (0,-1,1,-2,2)],float)
SPLITS=dict(pilot=(380001,256),space=(380002,1024),fit=(380010,16384),dev=(380011,2048),
            cal=(380012,2048),test=(380013,2048),repeat=(380014,2048))
# Keep the ABC1 two-inertia equations and sign convention. Vary the plant once per physical ms.
SRC=old.SRC.split('extern "C"')[0]+r"""
struct World{
  Plant b;
  double jump,drive,limit,damp,z[5];
  bool stream;
  World(const double* d,const double* u,bool continuous):
     b{d[0],d[1]*(1+.37*u[0]),d[2]*(1+.20*u[3]),d[3]*(1+.40*u[4]),d[4],d[5]*(1+.28*u[1]),d[6],
        d[7],d[8],d[9]*(1+.50*u[2]),d[10]*(1+.50*u[5]),.050*u[15],int(d[11])},
     jump(.43*u[11]),drive(.28*u[12]),limit(.32*u[13]),damp(.45*u[14]),stream(continuous){
     for(int k=0;k<5;k++)z[k]=u[k+6];
  }
  Plant at(int tick) const {
     Plant a=b;
     if(tick>=240){
        double phase=(tick-240+.5)/360.;
        a.jl*=1.+jump; a.kp*=1.+phase*drive;a.imax*=1.+phase*limit;a.c*=1.+phase*damp;
     }
     return a;
  }
  void reset(double* x)const{
    if(stream)return;
    // Fixture release, a boundary intervention. The two sides share the unknown common displacement.
    x[0]=.009*z[0];x[2]=x[0]-.003*z[1];
    x[1]=.56*z[2];x[3]=.42*z[3];x[4]=0.;x[5]=0.;x[6]=.92*z[4];
  }
};

struct Burden{
 double ip=0,sp=0,i2=0,s2=0,sat=0;
 void add(const Plant& a,const double* x){
    double sh=a.shaft(x);
    ip=max(ip,abs(x[4])); sp=max(sp,abs(sh));
    i2+=x[4]*x[4];s2+=sh*sh;
    sat+=abs(a.kp*(x[5]-x[0])-a.kd*x[1])>=a.kt*a.imax;
 }
 void set(double* dst,double count)const{
    dst[0]=ip;dst[1]=sqrt(i2/count);dst[2]=sp;dst[3]=sqrt(s2/count);dst[4]=sat/count;
 }
};
struct State{
 double x[7]={};Burden all,job;
 double mse=0,peak=0;
 void ms(const Plant &a,double u,double target,int t,int sub){
    a.ms(x,u,0,sub);all.add(a,x);
    if(t>=360){
      job.add(a,x);
      double err=x[2]-target;
      mse+=err*err;peak=max(peak,abs(err));
    }
 }
 void fill(double* dst)const{
    dst[0]=1000*sqrt(mse/240);job.set(dst+1,240);all.set(dst+6,600);
    dst[11]=1000*peak;dst[12]=1000*x[2];dst[13]=x[3];
 }
};
extern "C" void simulate(int n,int count,int sub,int ticks,const double* d,const double* u,const double* c,
       const double* menu,double* obs,double* state,double* metrics,double* seen){
 for(int j=0;j<n;j++){
    const double* cmd=c+j*60;
    const double* par=d+j*13;
    World w(par,u+j*16,par[12]>0);
    State h;
    for(int t=0;t<ticks;t++){
        if(t==240)w.reset(h.x);
        auto a=w.at(t);
        h.ms(a,t<a.lag?0:cmd[(t-a.lag)/10],0,t,sub);
        if(t%10==9){
            auto ptr=obs+(j*(ticks/10)+t/10)*2;
            ptr[0]=h.x[0];ptr[1]=h.x[4];
        }
    }
    auto ptr=state+j*12;
    copy(h.x,h.x+7,ptr);h.all.set(ptr+7,ticks);
    if(count==0)continue;
    for(int act=0;act<count;act++){
      const double* off=menu+(j*count+act)*24;
      State trial=h;
      for(int t=360;t<600;t++){
        auto a=w.at(t);
        int k=(t-a.lag)/10;
        double ref=cmd[k]+(k>=36?off[k-36]:0.);
        trial.ms(a,ref,cmd[t/10],t,sub);
        if(seen && t%10==9){
           auto dst=seen+((j*count+act)*24+t/10-36)*2;
           dst[0]=trial.x[0];dst[1]=trial.x[4];
        }
      }
      trial.fill(metrics+(j*count+act)*14);
    }
 }
}
"""
def signature():return [sha(Path(__file__)),old.identity()]
def compile_kernel(src,name):
    lib=HOME/(name+"_"+hashlib.sha256(src.encode()).hexdigest()[:16]+".so")
    if not lib.exists():
        tmp=lib.with_suffix(f".{os.getpid()}.part")
        subprocess.run(["g++","-std=c++17","-ffp-contract=off","-O3","-x","c++","-shared","-fPIC","-","-o",str(tmp)],
                       input=src,text=True,check=True)
        tmp.replace(lib)
    return lib
@lru_cache(maxsize=1)
def function():
    func=ct.CDLL(str(compile_kernel(SRC,"physical"))).simulate
    func.argtypes=[ct.c_int]*4+[ct.c_void_p]*8
    func.restype=None
    return func

def run(d,u,c,menu=None,sub=2,ticks=360,feedback=False):
    n=len(c)
    count=0 if menu is None else menu.shape[1]
    check(ticks in range(10,361,10) and (not count or ticks==360) and sub>=2,"timing")
    check(d.shape==(n,13) and u.shape==(n,16) and c.shape==(n,60),"dimensions")
    check(np.isfinite(u).all() and abs(u).max()<=1.11 and np.all((d[:,11]>=1)&(d[:,11]<10)),"domain")
    if menu is not None:check(menu.shape==(n,count,24),"offsets")
    obs=np.empty((n,ticks//10,2));state=np.empty((n,12))
    y=np.empty((n,count,14));future=np.empty((n,count,24,2)) if feedback else None
    arrays=[np.ascontiguousarray(x,dtype=np.float64) if x is not None else None for x in (d,u,c,menu,obs,state,y,future)]
    function()(n,count,sub,ticks,*[x.ctypes.data if x is not None else None for x in arrays])
    check(all(np.isfinite(x).all() for x in arrays[4:] if x is not None),"nonfinite")
    return obs,state,y,future

def draws(seed,start,n):
    # Key by immutable 32-parent block. Never cross folds or use device labels at inference.
    check(start%32==0 and n<=32,"draw n")
    rng=np.random.default_rng([seed,start,381])
    U=lambda l,h:rng.uniform(l,h,32)[:n]
    d=np.stack([U(.00092,.00145),U(.0046,.008),U(102,154),U(.21,.38),
                U(.53,.78),U(17.,28.),U(.13,.24),U(850.,1420.),U(155.,390.),U(1.95,2.85),
                U(.045,.106),np.floor(U(1.,6.)),np.zeros(n)],-1)
    z=rng.uniform(-1.,1.,(32,16))[:n]
    # Both directions of change; make single factors measurable in the paired study.
    z[:,11]=np.sign(z[:,11])*(.35+.65*abs(z[:,11]))
    z[:,12:15]=np.sign(z[:,12:15])*(.22+.78*abs(z[:,12:15]))
    cmd=np.zeros((n,60))
    for first in (0,24):
        tau=np.arange(1,13)/12.
        cmd[:,first:first+12]=U(.006,.045)[:,None]*np.sin(U(3.,8.)[:,None]*tau)*np.sin(np.pi*tau)**2
    # Causal task reference known in advance. Different ramp widths and reversal directions.
    t=np.arange(1,25)[None,:]
    width=U(1.,7.)[:,None];onset=U(7.,16.)[:,None]
    amp=U(.033,.151)[:,None]*np.sign(U(-1.,1.))[:,None]
    cmd[:,36:]=amp*(np.minimum(1.,t/width)-U(.3,1.65)[:,None]*np.clip((t-onset)/width,0.,1.))
    step=U(.011,.045)
    noise=rng.normal(size=(32,60,2))[:n]
    return dict(d=d,z=z,c=cmd,step=step,noise=noise)
def apply_case(raw,family,probe):
    n=len(raw["d"])
    d=raw["d"].copy();u=raw["z"].copy();c=raw["c"].copy()
    fam=np.broadcast_to(family,(n,));act=np.broadcast_to(probe,(n,))
    check(np.isin(fam,np.arange(len(FAMILY))).all() and np.isin(act,np.arange(len(PROBES))).all(),"views")
    d[:,12]=(fam==5)
    u[~np.isin(fam,[1,4]),6:11]=0
    u[~np.isin(fam,[2,4,5]),11]=0
    u[~np.isin(fam,[3,4,5]),12:15]=0
    plans=np.array([[0.]*12,[0.,1,1,1,1,-1,-1,-1,-1,0,0,0],[0.,0,2,0,0,0,-2,0,0,0,0,0],
                    [0.,.25,.6,.92,1.,.6,0.,-.6,-1.,-.6,-.25,0.]])
    plans[3]*=np.sqrt(8/(plans[3]**2).sum())
    c[:,12:24]=plans[act]*.029
    return d,u,c
def actions(step,grid=GRID):
    m=np.zeros((len(step),len(grid),24))
    m[:,:,:2]=grid[None,:,0,None]*step[:,None,None]
    m[:,:,4:6]=grid[None,:,1,None]*step[:,None,None]
    return m
def quant(y,eps,std=SIGMA):return np.rint((y+eps*std)/QUANT)*QUANT
def outputs(d,z,cmd,step,sub=4):
    h,x,y,_=run(d,z,cmd,actions(step),sub=sub)
    return dict(h=h,state=x,metrics=y)
def space(tag,start):
    seed,n=SPLITS[tag]
    f=HOME/tag/f"{start:05d}.npz"
    if f.exists():
        with np.load(f) as q:np.testing.assert_array_equal(q["sig"],signature())
        return
    raw=draws(seed,start,32)
    out=[]
    for family in range(len(FAMILY)):
        temp=[]
        for probe in range(len(PROBES)):
            temp.append(outputs(*apply_case(raw,family,probe),raw["step"]))
        out.append(temp)
    pack={k:np.stack([np.stack([v[k] for v in row],1) for row in out],1) for k in out[0][0]}
    # Same probe-independent prefix, same reset/trajectory even if previous actions change, except stream.
    check((pack['h'][:,:,:,:12]==pack['h'][:,0:1,0:1,:12]).all(),"prefix")
    check((pack['h'][:,:5,:,24:]==pack['h'][:,:5,:1,24:]).all(),"reset")
    save(f,sig=np.array(signature()),root=seed,**raw,**pack)
def task(job):
    space(*job)
def generate(tags):
    verify();function()
    jobs=[]
    for tag in tags:
        check(tag in ("pilot","space"),"dedicated folds only")
        (HOME/tag).mkdir(exist_ok=True)
        jobs.extend((tag,i) for i in range(0,SPLITS[tag][1],32))
    with ProcessPoolExecutor(int(os.getenv("AS_WORKERS",19))) as pool:
        for i,_ in enumerate(pool.map(task,jobs)):
            if i%4==0:print("blocks",i+1,len(jobs),flush=True)
    print("complete",tags)
if __name__=="__main__":generate(sys.argv[1:])
