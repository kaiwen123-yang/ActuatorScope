// Offline controller only. No plant parameters, true state or future feedback at this API.
#include "p13_core.cpp"

namespace drive17 {
using p13::Planner;
using p13::Error;

// Both searches evaluate an incumbent and exactly 108 alternatives per world.
// Local control: 9 continuous coordinates x 12 offsets around the current fit.
static void search(Planner& q, bool discrete) {
    for(int m=0; m<4; ++m) {
        const P init=q.theta[0][m];
        P winner=init;
        Error e{};
        double best=q.residual(init,e);
        auto compare=[&](const P& trial){
            double value=q.residual(trial,e);
            if(value<best) {best=value; winner=trial;}
        };
        if(discrete) {
            for(double lag: {1.,2.,3.,4.}) for(double f: {1.,.45,.22})
            for(double v: {5.,12.,1.e4}) for(double a: {1250.,5000.,1.e8}) {
                P p=init;
                p[7]=lag; p[10]=f; p[11]=v; p[12]=a;
                compare(p);
            }
        } else {
            for(int k=0;k<p13::F;k++) if(p13::axes[k]!=2) {
                for(double step: {.005,.02,.05,.10,.25,.50}) for(double sign: {-1.,1.}) {
                    int j=p13::axes[k];
                    P p=init;
                    p[j]=std::clamp(p[j]+sign*step*p13::scale[k],p13::lo[k],p13::hi[k]);
                    compare(p);
                }
            }
        }
        q.theta[0][m]=winner;
    }
}

// Same 96-entry initializer on the original 200 slots for every arm.
// No planner.reserve() at cut=240: its legacy scratch buffer only holds 223 slots.
static void identify(Planner& q, const double* last40, int variant) {
    q.reserve(0,0);
    if(variant>=2 && variant!=6) {
        std::memcpy(q.rx+200,last40,40*sizeof(p13::Row));
        q.cut=240;
    }
    q.improve();
    if(variant>=3) {
        search(q,variant!=3);
        q.improve();
    }
    q.gn=false;
}

// Remaining-window sensitivity. Normalize only by remaining duration.
// This is an alternative cost, not an estimate of unobserved past load angle.
static int remaining(const Planner& q) {
    if(q.time==0) return q.select(1);
    int pick=0, n=200-q.time;
    double best=1.e100;
    for(int j=0;j<49;j++) {
        double cost=0.;
        for(int m=0;m<4;m++) {
            double sum=0.;
            for(int t=0;t<n;t++) {
                double e=q.base[m][j][t]-1000.*q.ref(q.time+t);
                sum+=e*e;
            }
            cost+=q.weight[m]*std::sqrt(sum/n);
        }
        if(cost<best) {best=cost;pick=j;}
    }
    return pick;
}
}

extern "C" int drive17_init(void* ptr, const double* last40, int variant) {
    if(variant<0 || variant>6) return -1;
    auto& q=*static_cast<p13::Planner*>(ptr);
    if(q.cut!=200 || q.nv!=1 || q.nm!=4 || q.time!=-1) return -2;
    drive17::identify(q,last40,variant);
    return q.cut;
}

extern "C" int drive17_next(void* ptr,int time,int previous,const double* received,
                            int variant,double* forecast,double* estimates,double* weights) {
    auto& q=*static_cast<p13::Planner*>(ptr);
    if(time<0 || time>187 || time%17 || previous<0 || previous>6 ||
       (time==0 ? q.time!=-1 : q.time!=time-17)) return -1;
    q.advance(time,previous);
    q.branches(0,1,false);
    int decisions[3];
    if(!q.update(received,decisions)) return -2;
    if(time==0) {
        std::fill_n(forecast,49*200,0.);
        for(int m=0;m<4;m++) {
            weights[m]=q.weight[m];
            std::copy_n(q.theta[0][m].data(),16,estimates+16*m);
            for(int j=0;j<49;j++) for(int t=0;t<200;t++)
                forecast[200*j+t]+=q.weight[m]*q.base[m][j][t];
        }
    }
    return variant==1 || variant==5 ? drive17::remaining(q) : decisions[1];
}
