// Double-precision RK4 reference for the P19 sampled controller.
// Only the seven continuous states evolve inside a tick.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>

namespace ref19 {
using Z=std::array<double,7>; // motor angle, motor speed, load angle, load speed, Iq, heat, friction
inline double bound(double x,double lim) {return std::clamp(x,-lim,lim);}
inline double capacity(double v,const double* p,const double* m) {
    double cap=p[15]*(.08+.045*std::exp(-v*v/.0144))*(1.+p[13]*(v>=0?1.:-1.));
    if(m[2]==3.) cap*=std::max(.5,1.-m[3]*std::min(1.,std::abs(v)/3.));
    return cap;
}
inline double force(const Z& z,const double* p,const double* m) {
    const double v=z[1];
    if(m[2]==1.) return capacity(v,p,m)*std::tanh(v/.03);
    return m[2]==2.?0.:z[6];
}
inline double shaft(const Z& z,const double* p,const double* m) {
    double d=z[0]-z[2],g=p[6]>0.?std::tanh(d/p[6]):1.;
    return m[0]*(d-p[6]*g)+m[1]*g*g*(z[1]-z[3]);
}
inline Z add(const Z& z,const Z& k,double h) {
    Z r;
    for(int l=0;l<7;l++) r[l]=z[l]+h*k[l];
    return r;
}
template<bool digital> void integrate(int n,int ticks,int branches,int steps,
    const double* init,const double* params,const double* mech,const double* external,
    const double* plan,const double* gain,double* trace,double* end,double* aux) {
    const double dt=.001/steps, half=dt/2., sixth=dt/6.;
    for(int r=0;r<n*branches;r++) {
        int j=r/branches;
        const double *p=params+16*j,*m=mech+4*j;
        double *s=end+19*r;
        std::memcpy(s,init+19*j,19*sizeof(double));
        Z x={s[0],s[1],s[2],s[3],s[4],s[8],s[9]};
        const double rate=6.283185307179586*p[5];
        const int mode=int(p[8]),aw=int(p[9]);
        for(int t=0;t<ticks;t++) {
            int index=r*ticks+t;
            double u=plan[index];
            if(gain[r]!=0.) {
                if(t%17==0){
                    const double seen=digital?std::round(s[15]*1.e4)*.0001:s[15];
                    s[16]=bound(u+gain[r]*(u-seen),.34);
                }
                u=s[16];
            }
            double eff=s[10+int(p[7])];
            s[14]=s[13]; s[13]=s[12]; s[12]=s[11]; s[11]=u;
            s[10]+=p[10]*(eff-s[10]);
            const double requested=1000*(s[10]-s[6]),target=bound(requested,p[11]);
            double dv=target-s[7];
            s[7]+=bound(dv,.001*p[12]);
            s[6]+=.001*s[7];
            const double e=s[6]-x[0],inner=bound(p[0]/p[1]*e,7.)-x[1];
            double raw=(mode==2?p[1]*inner:p[0]*e-p[1]*x[1])+(mode==0?0:s[5]);
            double limit=p[3]*std::max(.6,1.-p[14]*x[5]),sat=bound(raw,limit);
            if(mode!=0) {
                double dz=mode==2?p[2]*.031*inner:p[2]*e;
                if(aw==0) dz+=18.*(sat-raw);
                if(aw==1 && dz*(raw-sat)>0.) dz=0;
                s[5]+=.001*dz;
                if(aw==2) s[5]=bound(s[5],.25*limit);
            }
            s[18]=s[17];s[17]=s[15];s[15]=x[0];
            const double ext=external[j*ticks+t],icmd=sat/.5994;
            auto derivative=[&](const Z& z,double& torque) -> Z {
                torque=shaft(z,p,m);
                double v=z[1];
                double mdot=(m[2]==0. || m[2]==3.)?
                    14.*v-14.*std::abs(v)*z[6]/capacity(v,p,m):0.;
                return {v,(.5994*z[4]-torque-force(z,p,m)-.012*v)/.0008766,
                        z[3],(torque-ext)/p[4],rate*(icmd-z[4]),
                        (.2975*z[4]*z[4]-.45*z[5])/12.,mdot};
            };
            double *y=trace+6*index;
            y[0]=x[0];y[1]=x[2];y[2]=x[4];y[3]=shaft(x,p,m);
            double integral=0.;
            for(int sub=0;sub<steps;sub++) {
                double t1,t2,t3,t4;
                Z a=derivative(x,t1);
                Z b=derivative(add(x,a,half),t2);
                Z c=derivative(add(x,b,half),t3);
                Z d=derivative(add(x,c,dt),t4);
                for(int l=0;l<7;l++)
                    x[l]+=sixth*(a[l]+2*b[l]+2*c[l]+d[l]);
                x[6]=force(x,p,m);
                integral+=sixth*(t1+2*t2+2*t3+t4);
            }
            y[4]=x[2];y[5]=x[3];
            double *a=aux+5*index;
            a[0]=integral*1000.;a[1]=u;a[2]=sat!=raw;a[3]=requested!=target;
            a[4]=std::abs(dv)>.001*p[12];
        }
        std::copy_n(x.data(),5,s);
        s[8]=x[5];s[9]=x[6];
    }
}
}
#define ABI int n,int t,int b,int j,const double *x,const double *p,const double *m,\
 const double *e,const double *a,const double *g,double *tr,double *z,double *aux
extern "C" void analog19(ABI){ref19::integrate<false>(n,t,b,j,x,p,m,e,a,g,tr,z,aux);}
extern "C" void digital19(ABI){ref19::integrate<true>(n,t,b,j,x,p,m,e,a,g,tr,z,aux);}
