// P29. P11 forward model differentiated in log Kp, log load inertia, log friction scale.
#include "p11_step.cpp"
#include <array>
#include <limits>

namespace p29 {
struct D {
    double x,d[3];
    D(double a=0.):x(a),d{0.,0.,0.}{}
    D(double a,double u,double v,double w):x(a),d{u,v,w}{}
};
inline D operator+(D a,D b) {return {a.x+b.x,a.d[0]+b.d[0],a.d[1]+b.d[1],a.d[2]+b.d[2]};}
inline D operator-(D a,D b) {return {a.x-b.x,a.d[0]-b.d[0],a.d[1]-b.d[1],a.d[2]-b.d[2]};}
inline D operator*(D a,D b) {return {a.x*b.x,a.x*b.d[0]+b.x*a.d[0],a.x*b.d[1]+b.x*a.d[1],a.x*b.d[2]+b.x*a.d[2]};}
inline D op(D a,double f,double g){return {f,a.d[0]*g,a.d[1]*g,a.d[2]*g};}
inline D operator/(D a,D b){
    double y=a.x/b.x;
    return {y,(a.d[0]-b.d[0]*y)/b.x,(a.d[1]-b.d[1]*y)/b.x,(a.d[2]-b.d[2]*y)/b.x};
}
inline D th(D a){double f=std::tanh(a.x);return op(a,f,1.-f*f);}
inline D ex(D a){double f=std::exp(a.x);return op(a,f,f);}
inline D sat(D a,D b){return a.x>b.x?b:a.x< -b.x?D()-b:a;}
using X=std::array<D,19>;
using P=std::array<double,16>;
inline X initial(double u){
    X s{};
    for(int i:{0,2,6,10,11,12,13,14,15,16,17,18})s[i]=D(u);
    return s;
}
inline D torque(D a,D q,D v,D w,const double* p){
    D g=p[6]>0.?th((a-q)/p[6]):D(1.);
    return 160.*(a-q-p[6]*g)+.28*g*g*(v-w);
}
inline void step(X& s,const double* p,double u0,double gain,int t,double ka,int* act=nullptr){
    D &a=s[0],&v=s[1],&q=s[2],&w=s[3],&i=s[4],&z=s[5],&pos=s[6],&vel=s[7],
      &heat=s[8],&fr=s[9],&filt=s[10],&last=s[15],&hold=s[16],&older=s[17],&previous=s[18];
    D u(u0);
    if(gain!=0.){
        if(t%17==0)hold=sat(u+gain*(u-last),.34);
        u=hold;
    }
    D eff=s[10+int(p[7])];
    for(int d=14;d>11;d--)s[d]=s[d-1];
    s[11]=u;
    filt=filt+D(p[10])*(eff-filt);
    D req=(filt-pos)*1000.,limv=D(p[11]);
    D target=sat(req,limv);
    D dv=target-vel,lima=.001*D(p[12]);
    if(act){act[0]+=std::abs(req.x)>limv.x;act[1]+=std::abs(dv.x)>lima.x;}
    vel=vel+sat(dv,lima);
    pos=pos+.001*vel;
    D kp(p[0],p[0],0.,0.),inertia(p[4],0.,p[4],0.),friction(p[15],0.,0.,p[15]);
    D e=pos-a,inner=sat(kp/p[1]*e,7.)-v;
    int mode=int(p[8]), aw=int(p[9]);
    D raw=(mode==2?p[1]*inner:kp*e-p[1]*v)+(mode==0?D(0.):z);
    D f=1.-p[14]*heat;
    D limit=p[3]*(f.x<.6?D(.6):f),cmd=sat(raw,limit);
    D dz=mode==2?p[2]*.031*inner:p[2]*e;
    if(mode!=0){
        if(aw==0)dz=dz+18.*(cmd-raw);
        if(aw==1 && dz.x*(raw.x-cmd.x)>0.)dz=0.;
        z=z+.001*dz;
        if(aw==2)z=sat(z,.25*limit);
    }
    previous=older; older=last; last=a;
    const double dt=.00025;
    for(int k=0;k<4;k++){
        i=i+ka*(cmd/.5994-i);
        D shaft=torque(a,q,v,w,p);
        D cap=friction*(.08+.045*ex((D()-v)*v/.0144))*(1.+p[13]*(v.x>=0?1.:-1.));
        D absv=v.x>=0?v:D()-v;
        fr=(fr+dt*14.*v)/(1.+dt*14.*absv/cap);
        v=v+dt*(.5994*i-shaft-fr-.012*v)/.0008766;
        w=w+dt*shaft/inertia;
        a=a+dt*v; q=q+dt*w;
        heat=heat+dt*(.2975*i*i-.45*heat)/12.;
    }
}
inline double alpha(const double* p){return 1.-std::exp(-6.283185307179586*p[5]*.00025);}
inline void emit(double* dest,D x){
    dest[0]=x.x;for(int j=0;j<3;j++)dest[j+1]=x.d[j];
}
extern "C" void path29(int n,int width,int stride,int flags,const double* h,const double* p,
                       const double* plans,const double* gains,const double* old,
                       double* output,double* state,double* active){
    for(int r=0;r<n*width;r++){
        int b=r/width;
        const double* u=h+240*b;
        const double *pre=(flags&1)?old+16*r:p+16*r;
        const double *post=(flags&2)?old+16*r:p+16*r;
        X z=initial(u[0]);int act[2]{};
        double ka=alpha(pre);
        for(int k=0;k<240;k++)step(z,pre,u[k],0.,k,ka,act);
        for(int k=0;k<19;k++)state[r*19+k]=z[k].x;
        active[r*4]=act[0]/240.;active[r*4+1]=act[1]/240.;
        int future[2]{};
        for(int j=0;j<7;j++){
            X s=z;ka=alpha(post);
            for(int t=0;t<200;t++){
                auto i=s[4];
                D tau;
                if(t%stride==0)tau=torque(s[0],s[2],s[1],s[3],post);
                step(s,post,plans[(b*7+j)*200+t],gains[b*7+j],t,ka,future);
                if(t%stride==0){
                    double* dest=output+((r*7+j)*(200/stride)+t/stride)*12;
                    emit(dest,s[2]);emit(dest+4,i);emit(dest+8,tau);
                }
            }
        }
        active[r*4+2]=future[0]/1400.;active[r*4+3]=future[1]/1400.;
    }
}
}
