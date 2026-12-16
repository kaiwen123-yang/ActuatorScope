// Offline counterfactual simulation. The controller, plant and action
// interventions are separate. Reuse P13E dynamics without modifying them.
#include "p13_core.cpp"
#include <vector>
#include <numeric>
#include <cstdint>

namespace cause {
using namespace p13;
using Request = std::vector<int>;

struct Plant {
    X x;
    P param;
    const double *noise;
    const int *source;
    const double *plan;
    const double *gain;
    double quant, known, angle;
    S sensors[203]{};
    double y[200]{};

    // Nothing from this method reaches the controller before the action
    // has been chosen. Reveal only delayed angle/current and timing marks.
    void step(int time,int action,Row* packet) {
        int n=std::min(17,200-time);
        double tr[17*9];
        X next;
        const double* cmd=plan+200*action+time;
        rollout(1,n,1,1,x.data(),param.data(),cmd,gain+action,tr,next.data(),y+time);
        x=next;
        for(int k=0;k<n;k++) sensors[time+k+3]={tr[9*k],tr[9*k+1]};
        if(time==187) return;
        for(int k=0;k<n;k++) {
            int t=time+k,s=source[t];
            double a=angle,i=0.;
            if(t>=3) {
                a=std::nearbyint(sensors[s+3][0]/quant+noise[2*s])*quant;
                i=std::nearbyint(sensors[s+3][1]/(100.*quant)+noise[2*s+1])*(100.*quant);
            }
            bool held=t<3 || (t>3 && source[t-1]==s);
            packet[k]={cmd[k],a,1000.*(a-angle),.001*(known==1.?t-s:2.),
                       held?1.:0.,i,quant,known};
            angle=a;
        }
    }
};

struct Search {
    p13::Planner observer;
    int n;
    const int8_t* force;
    int8_t *action,*gn;
    double *y;
    int nodes=0;
    Search(const double* bank,const double* rx,const double* committed,
           const double* plan,const double* gain,const double* ref,
           int count,const int8_t* forced,int8_t* acts,int8_t* policy,double* out)
        :observer(bank,plan,gain,ref,rx,committed,200,4,0,1,0),
         n(count),force(forced),action(acts),gn(policy),y(out) {}

    void visit(const Plant& actual, int k, int previous, const double* packet,
               const Request& ids) {
        auto& q=observer;
        const int t=k*17;
        // reserve(0) initializes the candidate bank once. Its software
        // fallback predictions are not used in this ideal-clock experiment.
        if(!k) q.reserve(0,0);
        q.advance(t,previous);
        q.branches(0,1,false);
        int pair[3];
        if(!q.update(packet,pair)){nodes=-1;return;}
        nodes++;
        Request branches[7];
        int executed[7]{};
        for(int r:ids) {
            int a=force[r*12+k];
            if(a==-1) a=pair[1]/7;
            action[r*12+k]=int8_t(a);
            gn[r*12+k]=int8_t(pair[1]);
            // Identical gain AND issued 17 ms target stream. Distinct
            // predicted 183 ms tails are not committed and cannot split state.
            branches[q.owner[a]].push_back(r);
            executed[q.owner[a]]=a;
        }
        X save[4];
        double recent[4];
        for(int m=0;m<4;m++) { save[m]=q.state[0][m]; recent[m]=q.recent[m]; }
        // A descendant only writes its own suffix of the sensor buffers.
        // Every visited prefix restores the four states and online scores.
        for(int j=0;j<7;j++) if(!branches[j].empty()) {
            int a=executed[j];
            Plant child=actual;
            Row received[17];
            child.step(t,a,received);
            if(k==11) {
                for(int r:branches[j]) std::copy_n(child.y,200,y+200*r);
                continue;
            }
            for(int m=0;m<4;m++) { q.state[0][m]=save[m]; q.recent[m]=recent[m]; }
            visit(child,k+1,a,received[0].data(),branches[j]);
            if(nodes<0) return;
        }
    }
};
}

extern "C" void cause_run(int batch,int workers,int queries,const double* bank,
    const double* rx,const double* committed,const double* plan,const double* gain,
    const double* ref,const double* cut,const double* param,const int* source,
    const double* noise,const int8_t* force,int8_t* action,int8_t* gn,double* y,int* nodes) {
#pragma omp parallel for schedule(dynamic,1) num_threads(workers)
    for(int i=0;i<batch;i++) {
        const double* h=rx+i*240*8;
        const double* u=plan+i*7*200;
        const double* g=gain+i*7;
        cause::Plant actual;
        std::copy_n(cut+19*i,19,actual.x.data());
        std::copy_n(param+16*i,16,actual.param.data());
        actual.noise=noise+400*i;
        actual.source=source+200*i;
        actual.plan=u;
        actual.gain=g;
        actual.quant=h[239*8+6];
        actual.known=h[239*8+7];
        actual.angle=h[239*8+1];
        cause::Search job(bank,h,committed+40*i,u,g,ref+200*i,queries,
            force+i*queries*12,action+i*queries*12,gn+i*queries*12,y+i*queries*200);
        cause::Request ids(queries);
        std::iota(ids.begin(),ids.end(),0);
        job.visit(actual,0,0,h+200*8,ids);
        nodes[i]=job.nodes;
    }
}
