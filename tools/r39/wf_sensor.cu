// Sensor phase only. The first five commands are fixed. No suffix trajectory or cost is evaluated.
#include "we_axis.cu"
extern "C" int prefix_only(int n,int p,int m,int L,const double* data,const double* prep,
                         const double* hidden,void* buf,double* sensors,double* state){
    head<<<(n*p*m+127)/128,128>>>(n,p,m,L,data,prep,hidden,static_cast<R*>(buf),sensors,state);
    return (int)cudaDeviceSynchronize();
}
