// Conditional derivative diagnostic for the unmodified P11 internal drive motion.
// Freeze each pilot's realized command stream, and treat the limit flags as local.
// Velocity is scaled to position per sample. Count amplification of a unit position
// perturbation inserted immediately before a tick on which neither limit binds.
#include "p11_step.cpp"
#include <algorithm>
#include <cmath>
struct Probe {
    double x=0.,v=0.,f=0.,min_gap=1.e90;
    double dx=0.,dv=0.,peak=0.,dva=0.,dxa=0.,peak_a=0.;
    int count=0, flips=0, last=-1, free=0, accel=0;
    void tick(double eff,const double* p){
        f+=p[10]*(eff-f);
        double z=(f-x)*1000.;
        bool vs=std::abs(z)>p[11];
        double diff=clip(z,p[11])-v;
        bool as=std::abs(diff)>.001*p[12];
        min_gap=std::min(min_gap,std::min(std::abs(std::abs(z)-p[11]),
                                          std::abs(std::abs(diff)-.001*p[12])));
        int mode=as?2:vs?1:0;
        if(last>=0 && last!=mode)flips++;
        last=mode;
        if(as){
            // In scaled velocity units the source term for log-amax is +/- a * dt^2.
            dx+=dv;
            dva+=std::copysign(1.e-6*p[12],diff);
            dxa+=dva;
            accel++;
        }else if(vs){
            dv=0.;dva=0.;
        }else{
            // Either continue the previous perturbation or insert a unit perturbation now.
            dv=std::max(1.,dx);dx=0.;
            dva=-dxa;dxa=0.;
            free++;
        }
        peak=std::max(peak,dx);
        peak_a=std::max(peak_a,std::abs(dxa));
        v+=clip(diff,.001*p[12]);x+=.001*v;
        count++;
    }
};
extern "C" int gain27(int n,const double* h,const double* p,const double* a,
                       const double* g,double* results){
    for(int b=0;b<n;b++)for(int w=0;w<4;w++){
        auto pars=p+(b*4+w)*16;
        double init[19]{},cut[19],trace[240*9],angle[240],zero=0.;
        for(int i:{0,2,6,10,11,12,13,14,15,16,17,18})init[i]=h[b*240];
        rollout(1,240,1,1,init,pars,h+b*240,&zero,trace,cut,angle);
        Probe base;
        base.x=base.f=init[0];
        for(int t=0;t<240;t++)base.tick(trace[9*t+7],pars);
        if(std::abs(base.x-cut[6])>1.e-8)return -1;
        double end[7*19],tr[7*200*9],q[7*200];
        rollout(1,200,7,1,cut,pars,a+b*7*200,g+b*7,tr,end,q);
        for(int i=0;i<7;i++){
            auto test=base;
            for(int t=0;t<200;t++)test.tick(tr[(200*i+t)*9+7],pars);
            if(std::abs(test.x-end[i*19+6])>1.e-8)return -2;
            auto r=results+((b*4+w)*7+i)*7;
            r[0]=base.peak;r[1]=test.peak;r[2]=test.peak_a;
            r[3]=test.accel/440.;r[4]=test.flips;r[5]=test.min_gap;r[6]=test.free;
        }
    }
    return 0;
}
