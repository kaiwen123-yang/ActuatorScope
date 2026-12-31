// Single-axis simulation under a shared, hidden apparatus and load. N systems, P pre-committed plans, M worlds, 49 tails.
#include <cmath>
#include <cuda_runtime.h>
namespace {
struct R {double q,v,c,err,E,peak,slew,u;};
__device__ double clip(double v,double bound){return fmax(-bound,fmin(v,bound));}
__device__ double load(double D,double a,double v,double limit){
    return D*((1.-a)+a*clip(v/limit,1.));
}
__device__ R sub(R z,const double* r,const double* world,int L,const double* pre,double a,
                 int first,int last,double* readings,double* states){
    const double J=r[0]*world[0],G=r[1],B=r[2],D=r[3],v0=r[4],dt=.02,h=dt/L;
    const double actual=D*world[1],s=world[2],zone=world[3],tau=world[4];
    double q=z.q,w=z.v,c=z.c,E=z.E,peak=z.peak,err=z.err,slew=z.slew,u=z.u;
    for(int t=first;t<=last;++t){
        int i=t-4;
        double target=t<=4?v0*dt*t:v0*.080-.145*fmin(i/8.,1.);
        double next=t<=4?pre[t-1]*(v0*(t-.5)*dt+B*v0/G)+(D+.04*v0)/G:
            target+(.5*dt+B/G)*(i<=8?-.145/.16:0.)+D/G*a;
        slew=fmax(slew,fabs(next-u));u=next;
        double avg=0.;
        for(int k=0;k<L;++k){
            peak=fmax(peak,fabs(c));
            double f=clip(G*(u-q)-B*w,2.4),drag=load(actual,s,w,zone);
            double x=q+.5*h*w,y=w+.5*h*(c-drag-.04*w)/J,I=c+.5*h*(f-c)/tau;
            double g=clip(G*(u-x)-B*y,2.4),b=load(actual,s,y,zone);
            avg+=I*I/L;
            q+=h*y;w+=h*(I-b-.04*y)/J;c+=h*(g-I)/tau;
        }
        if(t<=4){readings[2*t-2]=q;readings[2*t-1]=c;}
        if(t==4||t==5){
            double* y=states+(t-4)*4;
            y[0]=q;y[1]=w;y[2]=c;y[3]=load(actual,s,w,zone);
        }
        peak=fmax(peak,fabs(c));E+=avg;err+=(q-target)*(q-target);
    }
    return {q,w,c,err,E,peak,slew,u};
}
__global__ void head(int n,int p,int m,int L,const double* a,const double* pre,const double* world,
                     R* A,double* x,double* state){
    int id=blockIdx.x*blockDim.x+threadIdx.x;
    if(id>=n*p*m)return;
    int i=id/(p*m);
    const double* r=a+5*i;const double* b=pre+5*(id/m);
    const double* h=world+5*(i*m+id%m);
    R z={0.,r[4],r[3]*h[1]+.04*r[4],0.,0.,0.,0.,(r[2]*r[4]+r[3]+.04*r[4])/r[1]};
    A[id]=sub(z,r,h,L,b,b[4],1,5,x+8*id,state+8*id);
}
__global__ void slide(int n,int p,int m,int L,const double* a,const double* world,const R* A,R* B){
    int t=blockIdx.x*blockDim.x+threadIdx.x;
    if(t>=n*p*m*7)return;
    int id=t/7,i=id/(p*m);
    B[t]=sub(A[id],a+5*i,world+5*(i*m+id%m),L,nullptr,-1.5+.5*(t%7),6,12,nullptr,nullptr);
}
__global__ void stop(int n,int p,int m,int L,const double* a,const double* world,const double* tail,
                     const R* B,double* cost){
    int t=blockIdx.x*blockDim.x+threadIdx.x;
    if(t>=n*p*m*49)return;
    int id=t/49,i=id/(p*m),k=t%49,j=(int)llround((tail[2*k]+1.5)*2.);
    R v=sub(B[7*id+j],a+5*i,world+5*(i*m+id%m),L,nullptr,tail[2*k+1],13,16,nullptr,nullptr);
    cost[4*t]=1000.*sqrt(v.err/16.);cost[4*t+1]=sqrt(v.E/16.);cost[4*t+2]=v.peak;cost[4*t+3]=v.slew;
}
}
extern "C" int ensemble(int n,int p,int m,int L,const double* data,const double* prep,const double* hidden,
                        const double* tails,void* buf1,void* buf2,double* signals,double* states,double* fees){
    int s=n*p*m;auto A=static_cast<R*>(buf1);auto B=static_cast<R*>(buf2);
    head<<<(s+127)/128,128>>>(n,p,m,L,data,prep,hidden,A,signals,states);
    slide<<<(s*7+127)/128,128>>>(n,p,m,L,data,hidden,A,B);
    stop<<<(s*49+127)/128,128>>>(n,p,m,L,data,hidden,tails,B,fees);
    return (int)cudaDeviceSynchronize();
}
