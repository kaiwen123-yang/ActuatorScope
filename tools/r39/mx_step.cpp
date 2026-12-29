// MX. Development only. Equations and SI units follow sixplant.py and engine26.py.
// Step an arbitrary causal state, including object z,v. Command delay is handled by caller.
#include <mujoco/mujoco.h>
#include <algorithm>
#include <cmath>

namespace {
constexpr int S=32, T=75, E=16;
inline double dot3(const double* a,const double* b) {
    return a[0]*b[0]+a[1]*b[1]+a[2]*b[2];
}
inline double positive(double x){return std::max(x,0.0);}
}

extern "C" int mx_step(const mjModel* m,mjData* d,int n,int sub,int link,
        const double* par,const double* q0,const double* a0,const double* g0,
        const double* point,const double* rest,const double* rotation,
        const double* command,const double* env,double* x,double* trace) {
    if(m->nv!=6 || m->nq!=6 || n<1 || sub<1 || link<1 || link>=m->nbody) return 1;
    const double* inertia=par,*k=par+6,*damp=par+12,*ba=par+18,*kt=par+24,
        *kp=par+30,*kd=par+36,*rate=par+42,*beta=par+48,*cap=par+54;
    const double dt=.001/sub;
    for(int t=0;t<n;++t) {
        const double* e=env+t*E;
        const int mode=int(e[0]);
        if(mode<0 || mode>3 || (mode==2 && e[5]<=0))return 2;
        double *o=trace+T*t;
        std::fill(o,o+T,0.);
        o[58]=1e100;
        auto rhs=[&](const double* z,double* dz,double fraction,bool store,bool mid){
            std::copy(z+12,z+18,d->qpos);
            std::copy(z+18,z+24,d->qvel);
            mj_kinematics(m,d); mj_comPos(m,d); mj_crb(m,d); mj_factorM(m,d);
            mj_comVel(m,d);
            double bias[6],rhsq[6],jac[18],tip[3],v[3]={},ext[3]={};
            mj_rne(m,d,0,bias);
            const double* R=d->xmat+9*link;
            for(int j=0;j<3;++j){
                tip[j]=d->xpos[3*link+j];
                // Match engine26 accumulation at the zero-extension switch.
                if(mode==3)for(int l=0;l<3;++l)tip[j]+=R[3*j+l]*point[l];
                else tip[j]+=dot3(R+3*j,point);
            }
            mj_jac(m,d,jac,nullptr,tip,link);
            for(int j=0;j<3;++j)for(int l=0;l<6;++l)v[j]+=jac[6*j+l]*z[18+l];
            double F=0,H=0,N=0;
            dz[30]=dz[31]=0;
            if(mode==1){
                // Independent, downward force source and upward elastic pad (B18).
                const double depth=e[2]-tip[2];
                F=depth>0?positive(e[3]*depth-e[4]*v[2]):0;
                H=e[1];ext[2]=F-H;
            }else if(mode==2){
                // Vertically guided object, finite hand compliance. Table acts ONLY on object.
                const double depth=e[2]-z[30];
                N=depth>0?positive(e[3]*depth-e[4]*z[31]):0;
                H=e[8]*(e[6]*(tip[2]-z[30])+e[7]*(v[2]-z[31]));
                dz[30]=z[31]; dz[31]=(H+N)/e[5]-9.81;
                ext[2]=-H; F=N;
            }else if(mode==3){
                // Guided tension. Independent remote anchor, including the released path.
                double stretch=e[12]+.001*fraction*e[13];
                for(int j=0;j<3;++j)stretch+=e[j+9]*(rest[j]-tip[j]);
                double vel=e[13];
                for(int j=0;j<3;++j)for(int l=0;l<6;++l)vel-=e[j+9]*jac[6*j+l]*z[18+l];
                F=stretch>0?positive(e[3]*stretch+e[4]*vel):0;
                for(int j=0;j<3;++j)ext[j]=F*e[9+j];
            }
            if(store){
                std::copy(z,z+S,o);std::copy(tip,tip+3,o+44);std::copy(v,v+3,o+47);
                o[50]=F;o[51]=H;o[52]=N;
                double tr=0;
                for(int j=0;j<9;++j)tr+=rotation[j]*R[j];
                o[53]=std::acos(std::clamp(.5*(tr-1),-1.,1.));
                std::copy(ext,ext+3,o+54);
            }
            o[57]=std::max(o[57],F);o[58]=std::min(o[58],F);
            if(mid){o[72]+=H/sub;o[73]+=N/sub;o[74]+=F/sub;}
            for(int j=0;j<6;++j){
                const double va=z[6+j],w=z[18+j],i=z[24+j];
                const double tau=k[j]*(z[j]-z[12+j])+damp[j]*(va-w);
                const double req=g0[j]+kp[j]*(a0[j]+command[6*t+j]-q0[j]-z[j])-kd[j]*va;
                dz[j]=va;dz[6+j]=(kt[j]*i-ba[j]*va-tau)/inertia[j];
                dz[12+j]=w;dz[24+j]=rate[j]*(std::clamp(req,-cap[j],cap[j])/kt[j]-i)-beta[j]*va;
                rhsq[j]=tau-m->dof_damping[j]*w-bias[j];
                for(int l=0;l<3;++l)rhsq[j]+=jac[6*l+j]*ext[l];
                if(store){o[32+j]=tau;o[38+j]=req;}
                o[59+j]=std::max(o[59+j],std::abs(i));
                o[65+j]=std::max(o[65+j],std::abs(tau));
                if(std::abs(req)>cap[j])o[71]=1;
            }
            mj_solveM(m,d,dz+18,rhsq,1);
        };
        double dx[S],tmp[S],dy[S];
        for(int b=0;b<sub;++b){
            rhs(x,dx,double(b)/sub,b==0,false);
            for(int l=0;l<S;++l)tmp[l]=x[l]+.5*dt*dx[l];
            rhs(tmp,dy,(b+.5)/sub,false,true);
            for(int l=0;l<S;++l)x[l]+=dt*dy[l];
        }
        for(int l=0;l<S;++l)if(!std::isfinite(x[l])||std::abs(x[l])>1e6)return 3;
    }
    return 0;
}
