// Simulation only. Compare 27 Halton triples per lag with the P17 catalogue.
#include "p17_drive.cpp"

namespace axis18 {
double radical(int n,int base) {
    double f=1.,v=0.;
    while(n){ f/=base; v+=f*(n%base); n/=base; }
    return v;
}
void refine(p13::Planner& q) {
    for(int m=0;m<4;m++) {
        const P init=q.theta[0][m];
        P winner=init;
        p13::Error r{};
        double best=q.residual(init,r);
        for(int lag=1;lag<=4;lag++) for(int i=1;i<=27;i++){
            P trial=init;
            trial[7]=lag;
            trial[10]=.16+.84*radical(i,2);
            trial[11]=2.5*std::pow(20.,radical(i,3));
            trial[12]=500.*std::pow(60.,radical(i,5));
            double score=q.residual(trial,r);
            if(score<best){best=score;winner=trial;}
        }
        q.theta[0][m]=winner;
    }
}
}
extern "C" int axis18_init(void* ptr,const double* last40) {
    auto& q=*static_cast<p13::Planner*>(ptr);
    if(q.cut!=200 || q.nv!=1 || q.nm!=4 || q.time!=-1) return -1;
    drive17::identify(q,last40,2);
    axis18::refine(q);
    q.improve();
    return q.cut;
}
