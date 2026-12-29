// Projection on normalized inequalities, with one nonnegative dual coordinate per row.
// Measures a feasible margin at fixed, bounded sweep counts. Not an exact max-margin LP.
#include <algorithm>
#include <cmath>
#include <vector>
#include <array>

namespace {
constexpr int D=48;
inline double dot(const double* __restrict a,const double* __restrict x){
    double sum=0.;
    #pragma omp simd reduction(+:sum)
    for(int j=0;j<D;++j)sum+=a[j]*x[j];
    return sum;
}
}
extern "C" int project_rows(int n,const double* matrix,const double* bound,const double* track,
           double target,double prefer,int max_iter,double* output,double* report){
    if(n<1||!matrix||!bound||!track||!output||!report||max_iter<=0||target<=0.)return 1;
    std::vector<double> dual(n);
    std::array<double,D> x;
    for(int j=0;j<D;++j){x[j]=-prefer*track[j];output[j]=0.;}
    double best=0.,norm=0.,last=0.;int used=0;
    for(int k=0;k<max_iter;++k){
        for(int r=0;r<n;++r){
            const int i=(k&1)?n-1-r:r;
            const double* a=matrix+D*i;
            const double v=target+dot(a,x.data())-bound[i];
            const double step=std::max(-dual[i],v);
            if(step!=0.){
                dual[i]+=step;
                #pragma omp simd
                for(int j=0;j<D;++j)x[j]-=step*a[j];
            }
        }
        if((k&3)!=3&&k+1<max_iter)continue;
        double maxv=0.;
        for(int j=0;j<D;++j)maxv=std::max(maxv,std::abs(x[j]));
        if(!std::isfinite(maxv))return 2;
        if(maxv<=1.e-12)continue;
        // Zero-slack rows give an upper bound on the step's margin. Positive-slack
        // rows can cap scaling even when the raw projection is still strictly feasible.
        double scale=1./maxv;
        double minbase=1.e30;
        for(int i=0;i<n;++i)if(bound[i]<=1.e-12)
            minbase=std::min(minbase,-dot(matrix+D*i,x.data()));
        if(minbase>0.){
            for(int i=0;i<n;++i)if(bound[i]>1.e-12){
                double c=dot(matrix+D*i,x.data());
                if(c>0.)scale=std::min(scale,bound[i]/(c+.6*minbase));
            }
        }
        double margin=1.e30;
        for(int i=0;i<n;++i)margin=std::min(margin,bound[i]-scale*dot(matrix+D*i,x.data()));
        if(margin>best+1.e-12){
            for(int j=0;j<D;++j)output[j]=scale*x[j];
            best=margin;norm=maxv;used=k+1;
        }
        last=margin;
        if(margin>.24 && k>=7)break;
    }
    report[0]=best;report[1]=used;report[2]=norm;report[3]=last;
    return 0;
}
