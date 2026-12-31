// Evaluate only the surviving programs under additional hidden settings, relative to their incumbent.
#include "we_axis.cu"
namespace {
__device__ R trial_wl(const double* a,const double* r,const double* pre,const double* tail,int count) {
    double obs[8],state[8];
    R start={0.,a[4],a[3]*r[1]+.04*a[4],0.,0.,0.,0.,(a[2]*a[4]+a[3]+.04*a[4])/a[1]};
    R v=sub(start,a,r,count,pre,pre[4],1,5,obs,state);
    v=sub(v,a,r,count,nullptr,tail[0],6,12,nullptr,nullptr);
    return sub(v,a,r,count,nullptr,tail[1],13,16,nullptr,nullptr);
}
__global__ void check_wl(int n,int m,const double* d,const double* settings,const double* c,
                         const double* suffix,const double* compare,const double* hypothesis,
                         unsigned char* flags,int L){
    int t=blockIdx.x*blockDim.x+threadIdx.x;
    if(t>=n*m)return;
    int k=t/m,h=t%m,b=(int)d[k];
    R u=trial_wl(settings+5*b,hypothesis+5*h,c+5*k,suffix+2*k,L);
    const double* ref=compare+3*(b*m+h);
    flags[t]=(1000.*sqrt(u.err/16.)>ref[0]+1.e-7?1:0)|
             (sqrt(u.E/16.)>ref[1]+1.e-7?2:0)|(u.peak>ref[2]+1.e-7?4:0);
}
}
extern "C" int eliminate(int n,int m,const double* idx,const double* settings,const double* c,
                         const double* suffix,const double* compare,const double* hypothesis,
                         unsigned char* flags,int L) {
    check_wl<<<(n*m+127)/128,128>>>(n,m,idx,settings,c,suffix,compare,hypothesis,flags,L);
    return (int)cudaDeviceSynchronize();
}
