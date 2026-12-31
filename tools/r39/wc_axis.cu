// One full period of decision latency. Share all physically identical trajectory prefixes.
#include "wb_axis.cu"
namespace {
struct Branch { double q,w,c,err,energy,peak,slew,prev; };
__device__ Branch part(Branch z,const double* row,int law,int L,const double* prep,double action,
                       int start,int last,double* obs){
    const double J=row[0],G=row[1],B=row[2],D=row[3],v0=row[4],dt=.020,c0=D+.04*v0,h=dt/L;
    double q=z.q,w=z.w,c=z.c,err=z.err,energy=z.energy,peak=z.peak,slew=z.slew,prev=z.prev;
    for(int t=start;t<=last;++t){
        int i=t-4;
        double target=i<=0?v0*dt*t:v0*.080-.145*fmin(i/8.,1.);
        double v=i<=8?-.145/.16:0.;
        double u=i<=0?prep[t-1]*(v0*(t-.5)*dt+B*v0/G)+c0/G:target+(.5*dt+B/G)*v+D/G*action;
        slew=fmax(slew,fabs(u-prev));prev=u;
        double ss=0.;
        for(int j=0;j<L;++j){
            peak=fmax(peak,fabs(c));
            double f=cap(G*(u-q)-B*w,2.4);
            double x=q+.5*h*w,y=w+.5*h*(c-drag(w,D,law))/J,tau=c+.5*h*(f-c)/.006;
            double f2=cap(G*(u-x)-B*y,2.4);
            ss+=tau*tau/L;
            q+=h*y;w+=h*(tau-drag(y,D,law))/J;c+=h*(f2-tau)/.006;
        }
        if(t<=4){obs[2*(t-1)]=q;obs[2*(t-1)+1]=c;}
        peak=fmax(peak,fabs(c));
        err+=(q-target)*(q-target);energy+=ss;
    }
    return {q,w,c,err,energy,peak,slew,prev};
}
__global__ void first(int n,int p,int L,const double* row,const double* prep,Branch* A,double* out){
    int id=blockIdx.x*blockDim.x+threadIdx.x;
    if(id>=n*2*p)return;
    const double* r=row+5*(id/(2*p));const double* h=prep+5*(id%p);
    double c=r[3]+.04*r[4];
    Branch x={0.,r[4],c,0.,0.,0.,0.,(r[2]*r[4]+c)/r[1]};
    A[id]=part(x,r,(id/p)%2,L,h,h[4],1,5,out+id*8);
}
__global__ void middle(int n,int p,int L,const double* row,const Branch* A,Branch* B){
    int id=blockIdx.x*blockDim.x+threadIdx.x;
    if(id>=n*2*p*7)return;
    int u=id/7;
    B[id]=part(A[u],row+5*(u/(2*p)),(u/p)%2,L,nullptr,-1.5+.5*(id%7),6,12,nullptr);
}
__global__ void last(int n,int p,int L,const double* row,const double* tail,const Branch* B,double* Y){
    int id=blockIdx.x*blockDim.x+threadIdx.x;
    if(id>=n*2*p*49)return;
    int u=id/49;int k=id%49,j=(int)llround((tail[2*k]+1.5)*2.);
    Branch r=part(B[u*7+j],row+5*(u/(2*p)),(u/p)%2,L,nullptr,tail[2*k+1],13,16,nullptr);
    Y[4*id]=1000.*sqrt(r.err/16.);Y[4*id+1]=sqrt(r.energy/16.);Y[4*id+2]=r.peak;Y[4*id+3]=r.slew;
}
}
extern "C" int locked(int n,int p,int L,const double* data,const double* prep,const double* tail,
                       void* Adata,void* Bdata,double* Y,double* obs){
    auto A=static_cast<Branch*>(Adata);auto B=static_cast<Branch*>(Bdata);
    first<<<(2*n*p+127)/128,128>>>(n,p,L,data,prep,A,obs);
    middle<<<(2*n*p*7+127)/128,128>>>(n,p,L,data,A,B);
    last<<<(2*n*p*49+127)/128,128>>>(n,p,L,data,tail,B,Y);
    return (int)cudaDeviceSynchronize();
}
