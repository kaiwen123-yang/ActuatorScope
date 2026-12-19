// P16-C. Read only a fitted Planner. No plant, future measurement or hardware interface.
#include "p13_core.cpp"
#include <memory>

namespace feedback {
using p13::Planner;
using p13::Row;
constexpr int streams=4, versions=5;

struct Continuation {
    double price[4][49], achieved[4][49], post[4][streams][4];
    int select(const double *w) const {
        int pick=0;
        double best=std::numeric_limits<double>::infinity();
        for (int j=0;j<49;j++) {
            double v=0.;
            for(int m=0;m<4;m++) v+=w[m]*price[m][j];
            if(v<best) {best=v;pick=j;}
        }
        return pick;
    }
};

// Input driver samples are fixed by an independent prediction seed. Each first
// action is simulated once per hypothesis. Only posterior observations vary.
int score(const Planner& q, double quant, bool known, const int *delay_stream,
          const double *noise, bool mask_all, double* out, int* changed) {
    const int t=q.time;
    if(q.nm!=4 || q.nv!=1 || t<0 || t>187 || t%17 || quant<=0.) return -1;
    std::fill(out,out+versions*7,0.);
    changed[0]=changed[1]=0;
    if(t==187) {
        for (int a=0;a<7;a++) for(int m=0;m<4;m++){
            double sq=0.;
            for(int i=0;i<13;i++){
                double err=q.base[m][7*a][i]-1000.*q.ref(t+i);
                sq+=err*err;
            }
            for(int h=0;h<versions;h++) out[7*h+a]+=q.weight[m]*std::sqrt(sq/13.);
        }
        return 0;
    }

    Continuation cases[7]{};
    for(int a=0;a<7;a++){
        auto child=std::make_unique<Planner>(q);
        child->advance(t+17,a);
        child->branches(0,1,false);
        auto& c=cases[a];
        // Original 200 ms cost: 17 current samples, then the first 183
        // samples of a fresh 200 ms GN4 plan.
        for(int m=0;m<4;m++){
            double prefix=0.;
            for(int i=0;i<17;i++){
                double e=q.base[m][7*a][i]-1000.*q.ref(t+i);
                prefix+=e*e;
            }
            for(int j=0;j<49;j++){
                c.price[m][j]=std::sqrt(child->squared[m][j]/200.);
                double sum=prefix;
                for(int i=0;i<183;i++){
                    double e=child->base[m][j][i]-1000.*q.ref(t+17+i);
                    sum+=e*e;
                }
                c.achieved[m][j]=std::sqrt(sum/200.);
            }
        }
        for(int world=0;world<4;world++) for(int r=0;r<streams;r++){
            Row packet[17]{};
            for(int i=0;i<17;i++){
                int tick=t+i, src=delay_stream[200*r+tick];
                if(src>=tick || src<tick-3) return -2;
                bool stale = mask_all || tick<3 ||
                             (tick>3 && src==delay_stream[200*r+tick-1]);
                packet[i][0]=q.request(a,tick);
                packet[i][4]=stale?1.:0.;
                if(stale) continue;
                const auto& sensor=child->history[0][world][240+src];
                const double* z=noise+2*(200*r+src);
                packet[i][1]=std::nearbyint(sensor[0]/quant+z[0])*quant;
                packet[i][5]=std::nearbyint(sensor[1]/(100.*quant)+z[1])*(100.*quant);
                packet[i][3]=.001*(known?tick-src:2);
            }
            // update reads only angle, current and packet timing. It does
            // not use posterior state from the preceding imaginary sample.
            std::copy(q.recent,q.recent+4,child->recent);
            int picks[3];
            if(!child->update(packet[0].data(),picks)) return -3;
            auto& w=c.post[world][r];
            std::copy(child->weight,child->weight+4,w);
            if(c.select(w)!=picks[1]) return -4;
        }
    }
    for(int a=0;a<7;a++){
        auto& c=cases[a];
        const int blind=c.select(q.weight);
        const int wrong=q.leader[(q.owner[a]+1)%q.nfirst];
        for(int world=0;world<4;world++){
            for(int r=0;r<streams;r++){
                // C4 cyclically transfers the innovation-induced posterior.
                // Candidate trajectories and their costs always belong to a.
                int informed=c.select(c.post[world][r]);
                int shifted=c.select(cases[wrong].post[world][r]);
                if(r<2) {
                    changed[0]+=informed!=blind;
                    changed[1]+=informed/7!=blind/7;
                }
                int ids[versions]={blind,informed,shifted,informed,informed};
                int counts[versions]={2,2,2,1,4};
                for(int h=0;h<versions;h++) if(r<counts[h])
                    out[7*h+a]+=q.weight[world]*c.achieved[world][ids[h]]/counts[h];
            }
        }
    }
    return 0;
}
}

extern "C" int p16_score(const void* planner,double quant,int known,const int* source,
                         const double* noise,int masked,double* out,int* changes) {
    return feedback::score(*static_cast<const p13::Planner*>(planner),quant,known!=0,
                           source,noise,masked!=0,out,changes);
}
