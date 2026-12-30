// Aggregate an unedited/modified pair of 2200 x 32 virtual traces using the NR feature order.
// The first twelve channels of interest start at column 12. Pre-edit samples are identical.
#include <algorithm>
#include <cmath>
extern "C" int nr_terms(const double* a,const double* b,const double* past,double* out) {
    if (!a || !b || !past || !out) return 1;
    for(int j=0;j<12;j++) {
        double* d=out+76*j;
        double e=0.,r=0.,eu=0.,ru=0.,m0=-1.,m1=-1.,at=0.;
        int t0=0,t1=0;
        for(int seg=0;seg<11;seg++) {
            double c=0.,k=0.,p0=-1.,p1=-1.,hi=-1.e300,lo=1.e300;
            for(int bucket=0;bucket<4;bucket++) {
                double u=0.,v=0.;
                const int begin=seg*200+bucket*50;
                for(int t=begin;t<begin+50;t++) {
                    const double x=a[t*32+12+j],y=b[t*32+12+j],delta=y-x;
                    const double x0=t?std::abs(x):std::max(past[j],std::abs(x));
                    const double x1=t?std::abs(y):std::max(past[j],std::abs(y));
                    if(x0>m0){m0=x0;t0=t;at=x1;}
                    if(x1>m1){m1=x1;t1=t;}
                    p0=std::max(p0,x0);p1=std::max(p1,x1);
                    hi=std::max(hi,delta);lo=std::min(lo,delta);
                    e+=x*delta;r+=delta*delta;c+=x*delta;k+=delta*delta;
                    u+=x;v+=delta;
                }
                u/=50.;v/=50.;eu+=u*v;ru+=v*v;
            }
            double* h=d+10+6*seg;
            h[0]=2.*c/3200.;h[1]=k/3200.;h[2]=p0;h[3]=p1-p0;h[4]=hi;h[5]=lo;
        }
        d[0]=2.*e/3200.;d[1]=r/3200.;d[2]=at-m0;d[3]=m1-at;
        d[4]=2.*eu*50./3200.;d[5]=ru*50./3200.;
        d[6]=m0;d[7]=m1;d[8]=t0;d[9]=t1;
        for(int seg=0;seg<11;seg++) d[12+6*seg]-=m0;
    }
    return 0;
}
