// Offline controller using the exact project-owned double-precision integrator.
// Compile with -I tools. Only *estimated* parameters enter this controller.
#include "p11_step.cpp"
#include <array>
#include <vector>

namespace {
constexpr int M=4, J=7, T=200, D=17, H=223, B=96, W=4;
using P = std::array<double,16>;
using X = std::array<double,19>;
using C = std::array<double,T>;
double robust(double x) { return std::sqrt(1.+x*x/9.)-1.; }

struct Moment {
    double sq=0, cross=0, mass=0;
    void add(double err, double kernel) {
        sq+=err*err;
        cross+=2*err*kernel;
        mass+=kernel*kernel;
    }
    double rms(double delta) const {
        return std::sqrt(std::max(0., (sq+delta*(cross+delta*mass))/T));
    }
};

struct Model {
    P bank[B], p[M];
    X x[M], prior[M];
    C plan[J], ref, kernel;
    double gains[J], init_error[M], recent[M]{}, correction[M]{};
    double sensor[M][D+3][2]{};
    double previous_sensor[M][3][2]{};
    Moment scores[M][J*J];
    int time=0, count=J, fallback=0;
    bool held=false;
    std::vector<double> scratch;
    Model(const double* catalog, const double* plans, const double* k, const double* r):
        scratch(B*H*9) {
        std::memcpy(bank,catalog,sizeof(bank));
        std::memcpy(plan,plans,sizeof(plan));
        std::memcpy(gains,k,sizeof(gains));
        std::memcpy(ref.data(),r,sizeof(ref));
        for(int t=0;t<T;t++) kernel[t]=std::exp(-(t+1.)/45.);
    }
    static X start(double u) {
        X s{};
        for(int i:{0,2,6,10,11,12,13,14,15,16,17,18}) s[i]=u;
        return s;
    }
    static double fit_loss(const double* rx, const double* tr) {
        double e=0;
        for(int t=0;t<H;t++) {
            int k=t-int(std::nearbyint(rx[t*8+3]*1000));
            if (k<0 || k>t || rx[t*8+4]!=0.) continue;
            e+=robust((tr[k*9]-rx[t*8+1])/.0006);
            e+=robust((tr[k*9+1]-rx[t*8+5])/.08);
        }
        return e/(2.*H);
    }
    void identify(const double* rx) {
        // Consume a copied prefix only, not the 17 later slots.
        std::vector<double> menu(B*H), y(B*H);
        X initial[B], z[B];
        double error[B], k[B]{};
        int idx[B];
        for(int i=0;i<B;i++) {
            idx[i]=i;
            initial[i]=start(rx[0]);
            for(int t=0;t<H;t++) menu[i*H+t]=rx[t*8];
        }
        rollout(B,H,1,W,initial[0].data(),bank[0].data(),menu.data(),k,scratch.data(),
                z[0].data(), y.data());
        for(int i=0;i<B;i++) error[i]=fit_loss(rx,scratch.data()+i*H*9);
        std::stable_sort(idx,idx+B,[&](int i,int j){return error[i]<error[j];});
        for(int i=0;i<M;i++) p[i]=bank[idx[i]];
        // Same two bounded coordinate sweeps as P11D, up to availability t=222.
        const int axes[]={0,4,3,1,5,10,15};
        const double low[]={16.8,.0033,1.701,.39,110.,.22,.6};
        const double high[]={39.2,.0087,3.969,.91,320.,1.,1.4};
        const double scale[]={28.,.006,2.835,.65,210.,1.,1.};
        double best=error[idx[0]];
        for(double step:{.22,.09}) for(int a=0;a<7;a++) {
            int c=axes[a];
            double center=p[0][c], pick=center;
            for(int sign:{-1,1}) {
                p[0][c]=std::clamp(center+sign*step*scale[a],low[a],high[a]);
                rollout(1,H,1,1,initial[0].data(),p[0].data(),menu.data(),k,
                        scratch.data(),z[0].data(),y.data());
                double candidate=fit_loss(rx,scratch.data());
                if(candidate<best) { best=candidate; pick=p[0][c]; }
            }
            p[0][c]=pick;
        }
        rollout(M,H,1,W,initial[0].data(),p[0].data(),menu.data(),k,scratch.data(),
                x[0].data(),y.data());
        for(int i=0;i<M;i++) {
            const double* tr=scratch.data()+i*H*9;
            init_error[i]=fit_loss(rx,tr);
            for(int t=0;t<3;t++) for(int s=0;s<2;s++)
                sensor[i][D+t][s]=tr[(H-3+t)*9+s];
            prior[i]=x[i];
        }
    }
    // Advance through a known command block (or a named hold hypothesis).
    void forward(const double* u, double gain, bool restore=false) {
        double in[M][D], k[M], y[M][D];
        X z[M];
        for(int i=0;i<M;i++) {
            k[i]=gain;
            std::copy(u,u+D,in[i]);
            if(!restore) for(int t=0;t<3;t++) for(int s=0;s<2;s++)
                previous_sensor[i][t][s]=sensor[i][D+t][s];
            if(restore) x[i]=prior[i];
        }
        rollout(M,D,1,W,x[0].data(),p[0].data(),in[0],k,scratch.data(),z[0].data(),y[0]);
        for(int i=0;i<M;i++) {
            x[i]=z[i];
            for(int t=0;t<3;t++) for(int s=0;s<2;s++)
                sensor[i][t][s]=previous_sensor[i][t][s];
            for(int t=0;t<D;t++) for(int s=0;s<2;s++)
                sensor[i][t+3][s]=scratch[(i*D+t)*9+s];
        }
    }
    void candidates(bool expanded) {
        // First forecast one complete 200 ms path for each 7-way policy.
        // For a two-stage policy, split at the issue boundary exactly.
        count=expanded?J*J:J;
        const int n=expanded?D:T;
        double u[M*J*T], k[M*J], q[M*J*T];
        X end[M*J];
        for(int i=0;i<M*J;i++) {
            k[i]=gains[i%J];
            for(int t=0;t<n;t++) {
                int a=time+t;
                u[i*n+t]=a<T ? plan[i%J][a] : ref[T-1];
            }
        }
        rollout(M,n,J,W,x[0].data(),p[0].data(),u,k,nullptr,end[0].data(),q);
        for(int i=0;i<M;i++) for(int j=0;j<J;j++) {
            Moment r{};
            for(int t=0;t<n;t++)
                r.add(1000*(q[(i*J+j)*n+t]-ref[std::min(T-1,time+t)]),kernel[t]);
            if(expanded) for(int a=0;a<J;a++) scores[i][j*J+a]=r;
            else scores[i][j]=r;
        }
        if(expanded) {
            constexpr int tail=T-D;
            double later[M*J*J], costs[M*J*J*tail];
            X after[M*J*J]; P pp[M*J];
            std::vector<double> cmds(M*J*J*tail);
            for(int l=0;l<M*J;l++) {
                pp[l]=p[l/J];
                for(int j=0;j<J;j++) {
                    later[l*J+j]=gains[j];
                    for(int t=0;t<tail;t++) {
                        int a=time+D+t;
                        cmds[(l*J+j)*tail+t]=a<T ? plan[j][a] : ref[T-1];
                    }
                }
            }
            rollout(M*J,tail,J,W,end[0].data(),pp[0].data(),cmds.data(),later,
                    nullptr,after[0].data(),costs);
            for(int i=0;i<M;i++) for(int j=0;j<J*J;j++) for(int t=0;t<tail;t++)
                scores[i][j].add(1000*(costs[(i*J*J+j)*tail+t]-
                  ref[std::min(T-1,time+D+t)]),kernel[D+t]);
        }
        // The fallback always evaluates the original 7 alternatives only.
        fallback=0;
        for(int j=1;j<J;j++)
            if(scores[0][diagonal(j)].sq<scores[0][diagonal(fallback)].sq) fallback=j;
    }
    int diagonal(int j) const { return count==J?j:j*(J+1); }
    int prepare(int t,int last,const double* suffix,bool use_hold) {
        time=t;
        held=(t==0 && use_hold);
        if (t==0) forward(suffix,0.);
        else forward(plan[last].data()+time-D,gains[last]);
        candidates(false);
        return fallback;
    }
    int update(const double* rx, int mode, double* info) {
        // A held suffix is replaced by actually emitted past targets only
        // after their receipt. Already prepared branches remain unchanged.
        if(held) {
            double u[D];
            for(int t=0;t<D;t++) u[t]=rx[t*8];
            forward(u,0.,true);
        }
        int valid=0;
        double score[M]{}, bias[M]{}, mass=0.;
        for(int t=0;t<D;t++) {
            int s=3+t-int(std::nearbyint(1000*rx[t*8+3]));
            if(s<0 || s>t+3 || rx[t*8+4]!=0.) continue;
            const double a=rx[t*8+1], current=rx[t*8+5];
            if(!std::isfinite(a) || !std::isfinite(current)) continue;
            valid++;
            double discount=std::exp((t-D+1.)/6.);
            mass+=discount;
            for(int i=0;i<M;i++) {
                double e=a-sensor[i][s][0];
                score[i]+=robust(e/.0006)+robust((current-sensor[i][s][1])/.08);
                bias[i]+=discount*clip(1000*e,10.);
            }
        }
        double weight[M], sum=0.;
        for(int i=0;i<M;i++) {
            if(valid) {
                double err=score[i]/(2*valid);
                recent[i]=time==0?err:.5*(recent[i]+err);
            }
            weight[i]=mode==1 ? 1. : 1./(1.+10.*init_error[i]);
            if(mode==3 || mode==5) weight[i]/=(1.+10.*recent[i]);
            if(mode==0) weight[i]=i==0;
            correction[i]=(mode==4 || mode==5) && valid ? .8*bias[i]/mass : 0.;
            sum+=weight[i];
        }
        for(int i=0;i<M;i++) {
            weight[i]/=sum;
            info[i]=weight[i];
            info[i+M]=correction[i];
        }
        double best=1e90;
        int choice=-1;
        for(int j=0;j<count;j++) {
            double val=0.;
            for(int i=0;i<M;i++) val+=weight[i]*scores[i][j].rms(correction[i]);
            if(val<best) { best=val; choice=j; }
        }
        info[2*M]=valid;
        info[2*M+1]=best;
        info[2*M+2]=choice;
        return choice<0?-1:(count==J?choice:choice/J);
    }
};
}

// This API has no device endpoints and receives no latent simulation truth.
extern "C" void* p12_init(const double* bank,const double* plans,const double* gain,
                          const double* ref,const double* rx) {
    auto *m=new Model(bank,plans,gain,ref);
    m->identify(rx);
    return m;
}
extern "C" int p12_prepare(void* ptr,int t,int last,const double* prefix,int held) {
    return static_cast<Model*>(ptr)->prepare(t,last,prefix,held);
}
extern "C" void p12_expand(void* ptr) {
    static_cast<Model*>(ptr)->candidates(true);
}
extern "C" int p12_update(void* ptr,const double* rx,int mode,double* info) {
    return static_cast<Model*>(ptr)->update(rx,mode,info);
}
extern "C" void p12_snapshot(void* ptr,double* param,double* state,double* out) {
    Model &m=*static_cast<Model*>(ptr);
    std::memcpy(param,m.p,sizeof(m.p));
    std::memcpy(state,m.x,sizeof(m.x));
    for(int i=0;i<M;i++) for(int j=0;j<m.count;j++) {
        auto &s=m.scores[i][j];
        auto *q=out+3*(i*m.count+j);
        q[0]=s.sq; q[1]=s.cross; q[2]=s.mass;
    }
}
extern "C" void p12_drop(void* ptr) { delete static_cast<Model*>(ptr); }
