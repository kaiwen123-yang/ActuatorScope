// AS-P13QD. Reduced position-response estimators, simulation only.
// No actuator firmware, gear-state equations, device bindings or feedback after the cut.
#include <algorithm>
#include <array>
#include <cmath>
#include <vector>

struct Oscillator {
    double q, v, frequency, damping, bound, loss;
    int delay;
    void advance(double u) {
        const double acc = frequency*frequency*(u-q)-2*damping*frequency*v;
        v += .001*std::clamp(acc, -bound, bound);
        q += .001*v;
    }
};

extern "C" void reduced(int n, int jobs, const double *rx, const double *plan,
                        const double *gain, const double *ref, double *out) {
#pragma omp parallel for schedule(static) num_threads(jobs)
    for (int i=0; i<n; ++i) {
        const double *h=rx+i*240*8;
        std::array<double,240> u{}, q{};
        std::array<int,240> ix{};
        for(int t=0;t<240;++t) {
            u[t]=h[t*8];
            q[t]=h[t*8+1];
            ix[t]=h[t*8+4]!=0 ? -1 : t-int(std::round(1000*h[t*8+3]));
        }
        std::vector<Oscillator> grid;
        for(double w:{30.,42.,55.,70.,87.,112.})
        for(double d:{.25,.50,.80,1.20})
        for(double a:{120.,280.,600.,1200.})
        for(int lag:{1,3,5,8,12}) {
            Oscillator m{u[0],0.,w,d,a,0.,lag};
            std::array<double,240> past{};
            for(int t=0;t<240;++t) {
                past[t]=m.q;
                m.advance(u[std::max(0,t-lag)]);
                if(ix[t]>=0 && ix[t]<=t) {
                    double v=200*(past[ix[t]]-q[t]);
                    m.loss += (1.+1.5*t/239.)*(std::sqrt(1.+v*v)-1.)/240.;
                }
            }
            grid.push_back(m);
        }
        std::stable_sort(grid.begin(),grid.end(),[](auto &a,auto &b){return a.loss<b.loss;});
        for(int k=0;k<8;++k) {
            for(int j=0;j<7;++j) {
                auto m=grid[k];
                double action[200], sum=0., head=0., tail=0., effort=0., contact=0.;
                double *z=out+((i*8+k)*7+j)*11;
                for(int t=0;t<200;++t) {
                    double r=plan[(i*7+j)*200+t];
                    double g=gain[i*7+j];
                    action[t]=(g==0.) ? r : (t%17==0 ? std::clamp(r+g*(r-m.q),-.34,.34) : action[t-1]);
                    int p=t-m.delay;
                    double v=m.v;
                    m.advance(p<0 ? u[240+p] : action[p]);
                    double e=(m.q-ref[i*200+t])*1000;
                    sum+=e*e;
                    if(t<80) head+=e*e;
                    if(t>=120) tail+=e*e;
                    effort+=std::abs(m.v-v);
                    contact+=std::abs(m.v-v)>.000999*m.bound;
                }
                z[0]=std::sqrt(sum/200.); z[1]=std::sqrt(head/80.); z[2]=std::sqrt(tail/80.);
                z[3]=effort; z[4]=contact/200.; z[5]=m.q-ref[i*200+199];
                z[6]=m.loss; z[7]=m.frequency; z[8]=m.damping; z[9]=m.bound; z[10]=m.delay;
            }
        }
    }
}
