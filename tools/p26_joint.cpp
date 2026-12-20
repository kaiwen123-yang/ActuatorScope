// P26. Exact P11 servo, forward sensitivities for filter gain, log speed and log acceleration.
// Delay is categorical. The only signals entering the profile fit are already available history.
#include "p11_step.cpp"
#include <array>
#include <limits>

namespace p26 {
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
    filt=filt+D(p[10],1.,0.,0.)*(eff-filt);
    D req=(filt-pos)*1000.,limv=D(p[11],0.,p[11],0.);
    D target=sat(req,limv);
    D dv=target-vel,lima=.001*D(p[12],0.,0.,p[12]);
    if(act){act[0]+=std::abs(req.x)>limv.x;act[1]+=std::abs(dv.x)>lima.x;}
    vel=vel+sat(dv,lima);
    pos=pos+.001*vel;
    D e=pos-a,inner=sat(p[0]/p[1]*e,7.)-v;
    int mode=int(p[8]), aw=int(p[9]);
    D raw=(mode==2?p[1]*inner:p[0]*e-p[1]*v)+(mode==0?D(0.):z);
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
        D cap=p[15]*(.08+.045*ex((D()-v)*v/.0144))*(1.+p[13]*(v.x>=0?1.:-1.));
        D absv=v.x>=0?v:D()-v;
        fr=(fr+dt*14.*v)/(1.+dt*14.*absv/cap);
        v=v+dt*(.5994*i-shaft-fr-.012*v)/.0008766;
        w=w+dt*shaft/p[4];
        a=a+dt*v; q=q+dt*w;
        heat=heat+dt*(.2975*i*i-.45*heat)/12.;
    }
}
inline double alpha(const double* p){return 1.-std::exp(-6.283185307179586*p[5]*.00025);}
inline void emit(double* dest,D x){
    dest[0]=x.x;for(int j=0;j<3;j++)dest[j+1]=x.d[j];
}
extern "C" void path26(int n,int width,int stride,int flags,const double* h,const double* p,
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
// Joint drive profiles. No future plans or labels are arguments of this function.
inline double cost(const double* h,const P& p,double* details=nullptr,double* H=nullptr,double* G=nullptr){
    double err=0.;int count=0;
    double tr[240*9],q[240],s[19]{},end[19],cmd[240],gain=0.;
    bool tangent=H!=nullptr;
    D hist[240][2];
    if(!tangent){
        for(int i:{0,2,6,10,11,12,13,14,15,16,17,18})s[i]=h[0];
        for(int k=0;k<240;k++)cmd[k]=h[8*k];
        rollout(1,240,1,1,s,p.data(),cmd,&gain,tr,end,q);
    }else{
        X x=initial(h[0]);double ka=alpha(p.data());
        for(int k=0;k<240;k++){
            hist[k][0]=x[0];hist[k][1]=x[4];
            step(x,p.data(),h[8*k],0.,k,ka);
        }
    }
    double sums[6]{};
    for(int k=0;k<240;k++){
        auto a=h+8*k;
        if(a[4]!=0.)continue;
        int src=k-int(std::nearbyint(a[3]*1000.));if(src<0)continue;
        count++;
        for(int c=0;c<2;c++){
            double scale=c?.08:.0006;
            double e=((tangent?hist[src][c].x:tr[9*src+c])-a[c?5:1])/scale;
            double v=std::sqrt(1.+e*e/9.);
            err+=v-1.;
            sums[c]+=e*e;
            if(k>=200)sums[2+c]+=e*e;
            if(tangent){
                auto g=hist[src][c].d;
                for(int i=0;i<3;i++){
                    G[i]-=e*g[i]/(scale*v);
                    for(int j=0;j<3;j++)H[3*i+j]+=g[i]*g[j]/(scale*scale*v);
                }
            }
        }
        if(k>=200)sums[4]++;
    }
    if(details){
        details[0]=err/(2.*std::max(count,1));
        for(int i=0;i<4;i++)details[1+i]=std::sqrt(sums[i]/(i<2?std::max(count,1):std::max(1.,sums[4])));
    }
    return err;
}
inline void refine(P& p,const double* h,double& best){
    double mu=.05;
    for(int k=0;k<4;k++){
        double H[9]{},g[3]{};
        cost(h,p,nullptr,H,g);
        for(int i=0;i<3;i++)H[4*i]+=mu*(H[4*i]+10.);
        for(int i=0;i<3;i++){
            for(int r=0;r<3;r++)if(r!=i){
                double ratio=H[r*3+i]/H[4*i];
                for(int j=i;j<3;j++)H[r*3+j]-=ratio*H[i*3+j];
                g[r]-=ratio*g[i];
            }
        }
        P a=p;
        a[10]=std::clamp(p[10]+clip(g[0]/H[0],.08),.16,1.);
        for(int j=1;j<=2;j++)a[10+j]*=std::exp(clip(g[j]/H[4*j],.125));
        a[11]=std::clamp(a[11],2.5,1.e4);a[12]=std::clamp(a[12],500.,1.e8);
        double loss=cost(h,a);
        if(loss<best){p=a;best=loss;mu*=.5;}else mu*=5.;
    }
}
extern "C" void profile26(int n,const double* rx,const double* old,double* dst,double* features){
    for(int b=0;b<n;b++){
        auto h=rx+b*240*8;
        for(int a=0;a<4;a++){
            P p;std::copy_n(old+(b*4+a)*16,16,p.data());
            cost(h,p,features+(b*8+a)*5);
        }
        for(int lag=1;lag<=4;lag++){
            double best=1e100;P chosen{};
            auto compare=[&](const P& a){
                double val=cost(h,a);if(val<best){chosen=a;best=val;}
            };
            for(int a=0;a<4;a++){
                P p;std::copy_n(old+(b*4+a)*16,16,p.data());
                p[7]=lag;compare(p);
            }
            P pivot=chosen;
            // 16 continuous, coupled alternatives. All drive coordinates vary together.
            for(int j=1;j<=16;j++){
                P p=pivot;
                auto u=[&](double v){return std::fmod(j*v,1.);};
                p[10]=.16+.84*u(.754877666);
                p[11]=3.*std::exp(std::log(12.)*u(.569840296));
                p[12]=650.*std::exp(std::log(32.)*u(.438579021));
                compare(p);
            }
            refine(chosen,h,best);
            int idx=b*4+lag-1;
            std::copy_n(chosen.data(),16,dst+idx*16);
            cost(h,chosen,features+(b*8+lag+3)*5);
        }
    }
}
}
