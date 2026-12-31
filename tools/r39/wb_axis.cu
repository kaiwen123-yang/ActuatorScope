// Double-precision reproduction of the MX two-law comparison, with identical envelopes on both arms.
#include <cmath>
#include <cuda_runtime.h>
#include <cstdint>
namespace {
__device__ double cap(double x,double lim){return fmin(lim,fmax(-lim,x));}
__device__ double drag(double w,double D,int law){
    return .04*w+D*(law?cap(w/.12,1.):1.);
}
__global__ void integrate(int N,int P,int K,int L,const double* parent,const double* prep,const double* tail,
                          double* Y,double* obs){
    const int ix=blockIdx.x*blockDim.x+threadIdx.x;
    if(ix>=N*2*P*K)return;
    const int k=ix%K,a=(ix/K)%P,m=(ix/(K*P))%2,b=ix/(K*P*2);
    const double J=parent[5*b],G=parent[5*b+1],B=parent[5*b+2],D=parent[5*b+3],v0=parent[5*b+4];
    const double dt=.020, h=dt/L, c0=D+.04*v0;
    double q=0.,w=v0,c=c0;
    double err=0.,energy=0.,peak=0.,slew=0.,prev=(B*v0+c0)/G;
    for(int t=1;t<=16;++t){
        const int i=t-4;
        const double target=i<=0?v0*dt*t:v0*.080-.145*fmin(i/8.,1.);
        const double v=i<=8?-.145/.16:0.;
        const double u=i<=0?prep[4*a+t-1]*(v0*(t-.5)*dt+B*v0/G)+c0/G:
                    target+(.5*dt+B/G)*v+D/G*tail[2*k+(i>8)];
        slew=fmax(slew,fabs(u-prev));prev=u;
        double ss=0.;
        for(int j=0;j<L;++j){
            peak=fmax(peak,fabs(c));
            const double f=cap(G*(u-q)-B*w,2.4);
            const double x=q+.5*h*w, y=w+.5*h*(c-drag(w,D,m))/J, z=c+.5*h*(f-c)/.006;
            const double f2=cap(G*(u-x)-B*y,2.4);
            ss+=z*z/L;
            q+=h*y;w+=h*(z-drag(y,D,m))/J;c+=h*(f2-z)/.006;
        }
        if(t<=4&&k==0){
            const int o=(((b*2+m)*P+a)*4+t-1)*2;
            obs[o]=q;obs[o+1]=c;
        }
        peak=fmax(peak,fabs(c));
        err+=(q-target)*(q-target);energy+=ss;
    }
    Y[ix*4]=1000.*sqrt(err/16.);Y[ix*4+1]=sqrt(energy/16.);Y[ix*4+2]=peak;Y[ix*4+3]=slew;
}
__global__ void regions(int n,int p,int k,const double* x,const uint8_t* valid,const double* g,double* risk){
    const int u=blockIdx.x*blockDim.x+threadIdx.x;
    if(u>=n*p)return;
    const int b=u/p,offset=(b*2*p+u%p)*k;
    const uint8_t* ok=valid+u*k;
    const double* a=x+4*offset;
    const double* c=a+4*p*k;
    double blind=INFINITY,r[4]={},sa[4]={},sb[4]={};
    for(int i=0;i<k;++i)if(ok[i]){
        const double A=a[4*i],B=c[4*i];
        blind=fmin(blind,.5*(A+B));
        double lo=-INFINITY,hi=INFINITY;
        for(int j=0;j<k;++j)if(ok[j]){
            const double da=A-a[j*4],db=B-c[j*4];
            if(da>=0.&&db>=0.&&(da>0.||db>0.||i>j)){lo=hi;break;}
            if(da>0.&&db<0.)lo=fmax(lo,log(da)-log(-db));
            if(da<0.&&db>0.)hi=fmin(hi,log(-da)-log(db));
            if(lo>=hi)break;
        }
        if(lo>=hi)continue;
        for(int t=0;t<4;++t){
            const double d=g[2*u+(t%2)]/(t<2?1.:4.);
            if(d<=1.e-12)continue;
            const double l=lo/d,h=hi/d;
            const double pa=normcdf(h+.5*d)-normcdf(l+.5*d);
            const double pb=normcdf(h-.5*d)-normcdf(l-.5*d);
            sa[t]+=pa;sb[t]+=pb;r[t]+=.5*(A*pa+B*pb);
        }
    }
    risk[u*6]=blind;
    double error=0.;
    for(int t=0;t<4;++t){
        const double d=g[2*u+(t%2)]/(t<2?1.:4.);
        bool keep=isfinite(blind)&&d>1.e-12;
        risk[u*6+1+t]=keep?r[t]:blind;
        if(keep)error=fmax(error,fmax(fabs(1.-sa[t]),fabs(1.-sb[t])));
    }
    risk[u*6+5]=error;
}
}
extern "C" int simulate(int n,int p,int k,int steps,const double* data,const double* prep,const double* tail,
                       double* Y,double* obs){
    integrate<<<(2*n*p*k+255)/256,256>>>(n,p,k,steps,data,prep,tail,Y,obs);
    return (int)cudaDeviceSynchronize();
}
extern "C" int integrate_risk(int n,int p,int k,const double* Y,const uint8_t* valid,const double* g,double* score){
    regions<<<(n*p+127)/128,128>>>(n,p,k,Y,valid,g,score);
    return (int)cudaDeviceSynchronize();
}
