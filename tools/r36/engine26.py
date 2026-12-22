"""E26. Native E21 equations, pinned MuJoCo CPU backend, optional passive axial dynamometer."""
from common import *
import sixplant as plant
import mujoco as mj
import ctypes as ct
import subprocess
from functools import lru_cache
ROOT=RUN/"er/learn26"
ROOT.mkdir(exist_ok=True,parents=True)
# Parameters and inertias come from sixplant. Kernel only integrates a simulation model.
SOURCE=r"""
#include <mujoco/mujoco.h>
#include <cmath>
#include <algorithm>
using namespace std;

extern "C" int simulate(const mjModel* m,mjData* d,int n,int sub,int link,int release,
                       const double* par,const double* q0,const double* a0,const double* g,
                       const double* point,const double* rest,const double* rotation,
                       const double* wire,const double* command,const double* load,double* trace){
 if(m->nv!=6||m->nq!=6||sub<1||n<1)return 1;
 const double *inertia=par,*k=par+6,*damp=par+12,*ba=par+18,*kt=par+24,*kp=par+30,
              *kd=par+36,*rate=par+42,*beta=par+48,*cap=par+54;
 double x[30],temp[30],dx[30],next[30],dt=.001/sub;
 for(int j=0;j<6;++j){
   x[j]=a0[j];x[6+j]=0;x[12+j]=q0[j];x[18+j]=0;x[24+j]=g[j]/kt[j];
 }
 auto rhs=[&](const double* z,double* dz,int tick,double* output){
   for(int j=0;j<6;++j){d->qpos[j]=z[12+j];d->qvel[j]=z[18+j];}
   mj_kinematics(m,d);mj_comPos(m,d);mj_crb(m,d);mj_factorM(m,d);mj_comVel(m,d);
   double bias[6],rhsq[6],jac[18],tip[3],external[3],travel=0,vel=0;
   mj_rne(m,d,0,bias);
   const double* R=d->xmat+9*link;
   for(int j=0;j<3;++j){
     tip[j]=d->xpos[3*link+j];
     for(int l=0;l<3;++l)tip[j]+=R[3*j+l]*point[l];
     travel+=(rest[j]-tip[j])*wire[j];
   }
   mj_jac(m,d,jac,nullptr,tip,link);
   for(int j=0;j<3;++j)for(int l=0;l<6;++l)vel-=wire[j]*jac[6*j+l]*z[18+l];
   double tension=(tick>=release||travel<=0)?0:max(0.,wire[3]*travel+wire[4]*vel);
   for(int j=0;j<3;++j)external[j]=load[3*tick+j]+wire[j]*tension;
   for(int j=0;j<6;++j){
     double v=z[6+j],w=z[18+j],i=z[24+j];
     double tau=k[j]*(z[j]-z[12+j])+damp[j]*(v-w);
     double req=g[j]+kp[j]*(a0[j]+command[6*tick+j]-q0[j]-z[j])-kd[j]*v;
     dz[j]=v;dz[6+j]=(kt[j]*i-ba[j]*v-tau)/inertia[j];dz[12+j]=w;
     dz[24+j]=rate[j]*(clamp(req,-cap[j],cap[j])/kt[j]-i)-beta[j]*v;
     rhsq[j]=tau-m->dof_damping[j]*w-bias[j];
     for(int l=0;l<3;++l)rhsq[j]+=jac[6*l+j]*external[l];
     if(output){output[30+j]=tau;output[36+j]=req;}
   }
   mj_solveM(m,d,dz+18,rhsq,1);
   if(output){
     copy(z,z+30,output);copy(tip,tip+3,output+42);output[45]=tension;
     double tr=0;
     for(int l=0;l<9;++l)tr+=rotation[l]*R[l];
     output[46]=acos(clamp((tr-1.)*.5,-1.,1.));
   }
 };
 for(int j=0;j<n;++j){
   for(int s=0;s<sub;++s){
     rhs(x,dx,j,s==0?trace+47*j:nullptr);
     for(int l=0;l<30;++l)temp[l]=x[l]+.5*dt*dx[l];
     rhs(temp,next,j,nullptr);
     for(int l=0;l<30;++l)x[l]+=dt*next[l];
   }
   for(int l=0;l<30;++l)if(!isfinite(x[l])||abs(x[l])>1e6)return 2;
 }
 return 0;
}
"""
@lru_cache(None)
def compile_engine():
    check(mj.__version__=="3.3.0","MuJoCo version")
    folder=ROOT/"build";folder.mkdir(exist_ok=True)
    root=Path(mj.__file__).parent
    name=hashlib.sha256((SOURCE+mj.__version__).encode()).hexdigest()[:20]
    path=folder/f"dyn_{name}.so"
    if not path.exists():
        local=folder/f"{name}_{os.getpid()}.so"
        subprocess.run(["g++","-std=c++17","-O3","-fPIC","-shared","-x","c++","-","-x","none",
           "-I"+str(root/"include"),str(root/"libmujoco.so.3.3.0"),"-Wl,-rpath,"+str(root),"-o",str(local)],
           input=SOURCE,text=True,check=True)
        local.replace(path)
    lib=ct.CDLL(str(path));fn=lib.simulate
    fn.restype=ct.c_int
    fn.argtypes=[ct.c_void_p]*2+[ct.c_int]*4+[ct.c_void_p]*11
    return fn

class Simulator:
    def __init__(self,mass,q):
        self.nominal=plant.Plant(mass,q,np.zeros((2,6)))
        p=self.nominal
        self.model=p.model
        self.data=mj.MjData(self.model)
        self.rotation=p.data.body("link6").xmat.copy()
        self.link=self.model.body("link6").id
        self.engine=compile_engine()
    def run(self,delta,request,sub=2,ext=None,wire=None,release=None,delay=None):
        n=len(request);p=self.nominal
        param=np.stack([plant.JROT,plant.K,plant.D*(1+delta[1]),plant.BA,plant.KT,plant.KP*(1+delta[0]),
               plant.KD,plant.RATE,plant.BETA,plant.CAP])
        if delay is None:delay=plant.DELAY_MS
        if ext is None:ext=np.zeros((n,3))
        if wire is None:wire=np.zeros(5)
        check(param.shape==(10,6) and request.shape==(n,6) and ext.shape==(n,3) and wire.shape==(5,),"simulation input")
        check(np.all(np.asarray(delay)>=0) and np.all(param>0) and n>0,"plant")
        cmd=np.vstack([p.q0,request])[np.maximum(np.arange(1,n+1)[:,None]-delay,0),np.arange(6)]
        args=[np.ascontiguousarray(v,dtype=np.float64) for v in (param,p.q0,p.a0,p.gravity,plant.POINT,p.tip0,self.rotation,wire,cmd,ext)]
        out=np.empty((n,47))
        result=self.engine(self.model._address,self.data._address,n,sub,self.link,n if release is None else release,
                              *[v.ctypes.data for v in args],out.ctypes.data)
        check(result==0 and np.isfinite(out).all(),"native integration")
        return out

def verify_engine():
    verify()
    errors=[]
    for i in range(4):
        q,F,delta=plant.sample(368000,i)
        for mass in plant.LOADS:
            p=plant.Plant(mass,q,delta)
            sim=Simulator(mass,q)
            t=np.arange(130)
            cmd=q+.012*np.sin(.06*t[:,None]+np.arange(6))
            force=F*((t>=30)&(t<85))[:,None]
            x,pos,req,_=p.trajectory(cmd,force,2)
            out=sim.run(delta,cmd,ext=force)
            expected=np.column_stack([x.reshape(len(t),-1),req,pos])
            err=np.abs(out[:,:45]-expected)
            check(err.max()<1e-7,"native mismatch "+str(err.max()))
            x2=sim.run(delta,cmd,wire=np.r_[F/np.linalg.norm(F),1200.,8.])
            alt=cmd.copy();alt[60:]+=.002
            z=sim.run(delta,alt,wire=np.r_[F/np.linalg.norm(F),1200.,8.])
            np.testing.assert_array_equal(z[:61],x2[:61])
            check((x2[:,45]>=0).all(),"unilateral")
            errors.append(float(err.max()))
    print("native-vs-E21",len(errors),max(errors),flush=True)
    return errors
if __name__=="__main__":verify_engine()
