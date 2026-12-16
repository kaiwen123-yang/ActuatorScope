// P14Q. Pure cost selection. The caller owns inference, clocks and transport.
#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
extern "C" int gate49(int task, int gn, const float *cost, const double *w, double tie, double threshold,
                      double *report) {
    if (gn < 0 || gn >= 49 || task < 0 || task >= 4) return -1;
    int winner = 0;
    for(int i=0;i<49;++i) {
        if(!std::isfinite(cost[i]) || cost[i]<0.f) return -1;
        if(cost[i]<cost[winner]) winner=i;
    }
    const double low=cost[winner], gap=double(cost[gn])-low;
    double mean=0., peak=0., m=std::numeric_limits<double>::infinity(), next=m;
    double row[7], col[7];
    std::fill_n(row,7,m); std::fill_n(col,7,m);
    double val=w[243]+w[task];
    for(int i=0;i<49;++i) {
        double r=std::log1p(double(cost[i])-low);
        mean+=r; peak=std::max(peak,r);
        if(r<m) {next=m;m=r;} else if(r<next) next=r;
        row[i/7]=std::min(row[i/7],r);
        col[i%7]=std::min(col[i%7],r);
        val+=w[42+i]*r;
    }
    double a=0., b=0.;
    for(int i=0;i<7;++i){a+=row[i];b+=col[i];}
    double z[10]={std::log1p(gap),std::sqrt(std::log1p(gap)),std::log1p(low),
                  mean/49.,peak,next,a/7.,b/7.,double(gn/7!=winner/7),double(gn%7!=winner%7)};
    const int offset=91+task*38;
    int hot[4]={gn/7,7+winner/7,14+gn%7,21+winner%7};
    for(int i:hot) val+=w[4+i]+w[offset+i];
    for(int i=0;i<10;++i) val+=(w[32+i]+w[offset+28+i])*z[i];
    report[0]=val;report[1]=gap;report[2]=winner;
    return (gap>tie && val>threshold) ? winner : gn;
}
