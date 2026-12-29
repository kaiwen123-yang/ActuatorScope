// Active-set projection onto A v <= b - r. Normalized rows, non-negative b.
// Solve dual nonnegative quadratic with ridge stabilizer and verify primal margin separately.
#include <algorithm>
#include <cmath>
#include <vector>

namespace {
constexpr int W=48,K=72;
inline double dot(const double* a,const double* x){
    double v=0.;
    #pragma omp simd reduction(+:v)
    for(int j=0;j<W;++j)v+=a[j]*x[j];
    return v;
}
}

extern "C" int active_direction(int n,const double* A,const double* b,const double* d,
       double reserve,double bias,int cap,double* out,double* status){
    if(n<=0||!A||!b||!d||!out||!status||reserve<=0.)return 1;
    double x[W],z[W],dual[K]={},G[K][K],C[K][K],u[K],y[K],h[K];
    int ids[K],size=0,steps=0,rem=0;
    std::vector<unsigned char> active(n,0);
    for(int j=0;j<W;++j)x[j]=z[j]=-d[j]*bias;
    auto row=[&](int j){return A+W*ids[j];};
    for(int round=0;round<cap;++round){
        double maxviol=1.e-11;
        int add=-1;
        for(int i=0;i<n;++i)if(!active[i]){
            const double viol=dot(A+W*i,x)+reserve-b[i];
            if(viol>maxviol){maxviol=viol;add=i;}
        }
        if(add<0||size>=K)break;
        active[add]=1;
        ids[size]=add;
        dual[size]=0.;
        ++size;
        for(;;){
            ++steps;
            if(steps>3*cap)return 3;
            for(int j=0;j<size;++j){
                for(int k=0;k<j;++k)G[j][k]=dot(row(j),row(k));
                G[j][j]=dot(row(j),row(j))+1.e-10;
                h[j]=reserve-b[ids[j]]+dot(row(j),z);
            }
            for(int j=0;j<size;++j){
                for(int k=0;k<=j;++k){
                    double v=G[j][k];
                    for(int t=0;t<k;++t)v-=C[j][t]*C[k][t];
                    if(j==k){
                        if(v<1.e-15)return 2;
                        C[j][k]=std::sqrt(v);
                    }else C[j][k]=v/C[k][k];
                }
                double v=h[j];for(int k=0;k<j;++k)v-=C[j][k]*u[k];
                u[j]=v/C[j][j];
            }
            double alpha=1.;int gone=-1;
            for(int j=size-1;j>=0;--j){
                double v=u[j];for(int k=j+1;k<size;++k)v-=C[k][j]*y[k];
                y[j]=v/C[j][j];
                if(y[j]<-1.e-11){
                    const double step=dual[j]/(dual[j]-y[j]);
                    if(step<alpha){alpha=step;gone=j;}
                }
            }
            if(gone<0){
                for(int j=0;j<size;++j)dual[j]=std::max(y[j],0.);
                break;
            }
            ++rem;
            for(int j=0;j<size;++j)dual[j]=std::max(0.,dual[j]+alpha*(y[j]-dual[j]));
            active[ids[gone]]=0;
            --size;
            ids[gone]=ids[size];dual[gone]=dual[size];
        }
        std::copy(z,z+W,x);
        for(int j=0;j<size;++j){
            const double l=dual[j];
            #pragma omp simd
            for(int k=0;k<W;++k)x[k]-=l*row(j)[k];
        }
    }
    double maxv=0.,primary=1.e99;
    for(int j=0;j<W;++j)maxv=std::max(maxv,std::abs(x[j]));
    for(int j=0;j<n;++j)if(b[j]<1.e-10)primary=std::min(primary,-dot(A+W*j,x));
    if(maxv<1.e-12||primary<1.e-11||!std::isfinite(maxv))return 4;
    double scale=1./maxv;
    for(int i=0;i<n;++i)if(b[i]>=1.e-10){
        double v=dot(A+W*i,x);
        if(v>0.)scale=std::min(scale,b[i]/(v+.65*primary));
    }
    for(int k=0;k<W;++k)out[k]=x[k]*scale;
    status[0]=size;status[1]=steps;status[2]=rem;status[3]=scale;
    return 0;
}
