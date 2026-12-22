"""ABC1. Finite-support double-inertia teacher, integrated in native code on D57."""
from common import *
from concurrent.futures import ProcessPoolExecutor, as_completed
import ctypes as ct
import subprocess, sys

BASE=RUN/"abc1"
BASE.mkdir(exist_ok=True)
ROOTS=dict(pilot=(370100,128),info=(370101,4096),fit=(370110,16384),dev=(370111,2048),
           cal=(370112,2048),fresh=(370113,4096),shift=(370114,4096))
W=32
BS=128
BITS=((np.arange(W)[:,None]>>np.arange(5))&1)
SRC=r"""
#include <algorithm>
#include <cmath>
using namespace std;
struct Plant {
  double ja,jl,k,c,kt,kp,kd,alpha,filter,imax,friction,load;
  int lag;
  double shaft(const double* x) const { return k*(x[0]-x[2])+c*(x[1]-x[3]); }
  void deriv(const double* x,double ref,double ext,double* y) const {
    const double shaft_t=shaft(x);
    double req=(kp*(x[5]-x[0])-kd*x[1])/kt;
    y[0]=x[1];
    y[1]=(kt*x[4]-shaft_t-.016*x[1]-friction*x[6])/ja;
    y[2]=x[3];
    y[3]=(shaft_t-.028*x[3]+ext+load)/jl;
    y[4]=alpha*(clamp(req,-imax,imax)-x[4])-35*x[1];
    y[5]=filter*(ref-x[5]);
    y[6]=(x[1]-sqrt(x[1]*x[1]+.0004)*x[6])/.025;
  }
  void ms(double* x,double u,double f,int sub) const {
    double dt=.001/sub,y[7],z[7];
    for(int i=0;i<sub;i++){
      deriv(x,u,f,y);
      for(int k=0;k<7;k++) z[k]=x[k]+.5*dt*y[k];
      deriv(z,u,f,y);
      for(int k=0;k<7;k++) x[k]+=dt*y[k];
    }
  }
};
// p: 12 physical numbers, lag, initial strain, bristle, initial speed.
extern "C" void simulate(int n,int sub,const double* pars,const double* cmd,
                         double* hist,double* state,double* after,double* targets) {
  for(int j=0;j<n;j++){
    const double* p=pars+j*16;
    const double* r=cmd+(j/32)*46;
    Plant a={p[0],p[1],p[2],p[3],p[4],p[5],p[6],p[7],p[8],p[9],p[10],p[11],int(p[12])};
    double x[7]={0,p[15],-p[13],0,0,0,p[14]};
    for(int t=0;t<240;t++){
      int d=t-a.lag;
      a.ms(x,d<0?0:r[d/10],0,sub);
      if(t%10==9){
        hist[(j*24+t/10)*2]=x[0];
        hist[(j*24+t/10)*2+1]=x[4];
      }
    }
    copy(x,x+7,state+7*j);
    // Only exogenous sign differs between future scenarios. Each first action shares an exact prefix.
    for(int u=0;u<3;u++){
      double z[7];copy(x,x+7,z);
      double ee=0,ip=0,tp=0,sat=0;
      auto run=[&](double* v,int tick,int b,int sign,double &e,double &i,double &tau,double &s){
        int d=tick-a.lag;
        double ref=r[(240+d)/10];
        if(d>=0&&d<20)ref+=(u-1)*r[44];
        if(d>=40&&d<60)ref+=(b-1)*r[44];
        double ext=(tick>=65&&tick<129)?sign*r[45]:0;
        a.ms(v,ref,ext,sub);
        double err=v[2]-r[24+tick/10];
        e+=err*err;i=max(i,abs(v[4]));tau=max(tau,abs(a.shaft(v)));
        s+=abs(a.kp*(v[5]-v[0])-a.kd*v[1])>=a.kt*a.imax;
      };
      for(int t=0;t<40;t++){
        run(z,t,1,0,ee,ip,tp,sat);
        if(t%10==9){
          int id=((j*3+u)*4+t/10)*2;
          after[id]=z[0];after[id+1]=z[4];
        }
      }
      for(int b=0;b<3;b++)for(int l=0;l<2;l++){
        double v[7];copy(z,z+7,v);
        double e=ee,i=ip,h=tp,s=sat;
        for(int t=40;t<200;t++)run(v,t,b,l*2-1,e,i,h,s);
        double* out=targets+((j*9+3*u+b)*2+l)*5;
        out[0]=1000*sqrt(e/200);out[1]=i;out[2]=h;out[3]=s/200;out[4]=1000*v[2];
      }
    }
  }
}
"""
ENGINE=BASE/("axis_"+hashlib.sha256(SRC.encode()).hexdigest()[:16]+".so")
def build():
    if not ENGINE.exists():
        temp=ENGINE.with_suffix(f".{os.getpid()}.part")
        subprocess.run(["g++","-O3","-ffp-contract=off","-std=c++17","-shared","-fPIC","-x","c++","-","-o",str(temp)],
                       input=SRC,text=True,check=True)
        temp.replace(ENGINE)

def simulate(p,cmd,sub):
    n=len(p)
    check(p.shape==(n,32,16) and cmd.shape==(n,46) and sub>=2,"plant input")
    p,cmd=[np.ascontiguousarray(x,dtype=np.float64) for x in (p,cmd)]
    arr=[np.empty((n,32,*s)) for s in [(24,2),(7,),(3,4,2),(9,2,5)]]
    fun=ct.CDLL(str(ENGINE)).simulate
    fun.argtypes=[ct.c_int,ct.c_int]+[ct.c_void_p]*6
    fun.restype=None
    fun(32*n,sub,*[v.ctypes.data for v in [p,cmd,*arr]])
    check(all(np.isfinite(y).all() for y in arr),"nonfinite")
    return arr

def design(seed,start,n):
    rng=np.random.default_rng([seed,start,117])
    U=lambda a,b:rng.uniform(a,b,(n,1))
    ix=np.arange(start,start+n)
    task=ix%4
    scale=.38+.62*(task[:,None]==np.arange(4))
    u,d,f,s,g=BITS.T
    P=np.empty((n,32,16));C=np.empty((n,46))
    P[:,:,0]=U(.00095,.0015)
    P[:,:,1]=U(.004,.007)*(1+scale[:,0:1]*(1-u)*.93+scale[:,3:4]*s*.45)
    P[:,:,2]=U(92,147)*(1-.28*scale[:,3:4]*s)
    P[:,:,3]=U(.19,.36)*(1+.36*g)
    P[:,:,4]=U(.54,.78)
    P[:,:,5]=U(18,29)*(1+.22*(2*g-1))
    P[:,:,6]=U(.115,.23)
    P[:,:,7]=U(815,1290)
    P[:,:,8]=1/(.0025+.0045*(1-d)*scale[:,1:2])
    P[:,:,9]=U(2.9,3.7)*(1-.59*u*scale[:,0:1])
    P[:,:,10]=U(.036,.085)+.082*f*scale[:,2:3]
    P[:,:,11]=.064*(1-f)*scale[:,2:3]*rng.choice([-1,1],(n,1))
    P[:,:,12]=1+d*np.rint(5*scale[:,1:2])
    P[:,:,13]=.0015*(s*2-1)*scale[:,3:4]
    P[:,:,14]=.81*(s*2-1)
    P[:,:,15]=.23*(s*2-1)*scale[:,3:4]
    phase=U(-2,2)
    a=U(.008,.062)
    wave=np.arange(24)*.01
    factor=np.where((ix//4)%4==0,.09,1.)[:,None]
    C[:,:24]=factor*a*(np.sin(wave*U(8,38)+phase)-np.sin(phase))
    C[:,20:24]+=U(-.014,.014)
    at=C[:,23:24]
    target=U(.025,.14)*rng.choice([-1,1],(n,1))
    C[:,24:44]=at+target*np.minimum(1.,np.arange(1,21)[None,:]/U(1.,7.))
    C[:,44:45]=U(.016,.064)
    C[:,45:46]=U(.025,.23)
    # Fixed public query. Neither unknown world nor future realized sign enters commands.
    return P,C,task

def identity():
    return sha(Path(__file__))
def generate(job):
    tag,j=job
    root,n=ROOTS[tag]
    folder=BASE/tag;folder.mkdir(exist_ok=True)
    path=folder/f"{j:05}.npz"
    if path.exists():
        with np.load(path) as z:check(str(z["source"])==identity() and int(z["seed"])==root,"stale data")
        return
    p,c,task=design(root,j,BS)
    q=p.copy()
    if tag=="shift":
        q[:,:,1]*=1.35
        q[:,:,2]*=.84
        q[:,:,12]+=1
    # Identical support for exact diagnostics. Teacher shift only for out-of-family transfer.
    ref=simulate(q,c,4)
    obs=simulate(p,c,2)
    values=dict(task=task,p=p,command=c)
    for prefix,data in zip(("ref","low"),(ref,obs)):
        for key,v in zip(("h","x","post","y"),data):values[prefix+key]=v.astype(np.float32)
    save(path,source=identity(),seed=root,**values)

def blocks(tag):
    return [BASE/tag/f"{j:05}.npz" for j in range(0,ROOTS[tag][1],BS)]
def load(tag,keys):
    rows=[]
    for path in blocks(tag):
        with np.load(path,allow_pickle=False) as a:
            check(str(a["source"])==identity() and a["seed"]==ROOTS[tag][0],"source")
            rows.append([a[k] for k in keys])
    return {k:np.concatenate(x) for k,x in zip(keys,zip(*rows))}

def main(tags):
    verify();build()
    tasks=[(t,j) for t in tags for j in range(0,ROOTS[t][1],BS)]
    with ProcessPoolExecutor(int(os.getenv('AS_WORKERS','19'))) as pool:
        futures=[pool.submit(generate,k) for k in tasks]
        for i,f in enumerate(as_completed(futures)):
            f.result()
            if i%8==0 or i+1==len(tasks):print("blocks",i+1,len(tasks),flush=True)
    print("done",tags)
if __name__=="__main__":main(sys.argv[1:] or list(ROOTS))
