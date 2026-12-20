// Causal, open-loop drive probes around each of eight full P11 pilot simulations.
// Feedback targets are regenerated from that pilot, not from recorded future signals.
#include "p11_step.cpp"
#include <array>
#include <algorithm>
#include <cmath>

namespace p27 {
constexpr int L=240,T=200,W=8,A=7,J=7,HD=16,FD=12;
struct Drive {
    int d; double f,v,a,r,x,speed;
    int flags=0;
    void tick(const double* u, int i) {
        double c=u[std::max(0,i-d)];
        r+=f*(c-r);
        double request=(r-x)*1000.;
        double goal=clip(request,v);
        double dv=goal-speed;
        flags=(std::abs(request)>v?1:0)+(std::abs(dv)>a/1000.?2:0);
        speed+=clip(dv,.001*a);
        x+=.001*speed;
    }
};
using Bank=std::array<Drive,J>;

inline bool init(Bank& states,const double* p,double start){
    Drive orig{int(p[7]),p[10],p[11],p[12],start,start,0.};
    states.fill(orig);
    int alt=orig.d>1?orig.d-1:2;
    states[1].d=alt;
    states[2].f+=(orig.f>.23?-.05:.05);
    states[3].v*=std::exp(-.08);
    states[4].a*=std::exp(-.08);
    // Keep d+(1-f)/f fixed if the compensating filter is feasible.
    const double denom=1./orig.f+orig.d-alt;
    bool valid=denom>=1. && denom<=1./.16;
    if(valid){states[5].d=alt;states[5].f=1./denom;}
    // Hold v/a constant.
    states[6].v=states[3].v;
    states[6].a=states[4].a;
    return valid;
}

inline void record(const Bank& bank,int last,double* h){
    int f=bank[0].flags;
    h[0]+=f==1;h[1]+=f==2;h[2]+=f==3;
    h[3]+=(last&1)&&!(f&1);h[4]+=(last&2)&&!(f&2);
    h[5]+=last!=f;
    double q[6]{};
    for(int i=0;i<6;i++){
        q[i]=1000.*(bank[i+1].x-bank[0].x);
        h[6+i]+=q[i]*q[i];
    }
    h[12]+=q[0]*q[1];h[13]+=q[2]*q[3];
}
extern "C" int probes27(int n,int stride,const double* hist,const double* params,
    const double* plan,const double* gains,double* past,double* demand,double* prediction,
    double* cut,double* switches){
    for(int b=0;b<n;b++){
        const auto h=hist+8*L*b;
        for(int w=0;w<W;w++){
            const auto p=params+(b*W+w)*16;
            double u[L+T]{},s[19]{},tr[L*9]{},q[L],zero=0.;
            for(int j=0;j<L;j++)u[j]=h[8*j];
            for(int i:{0,2,6,10,11,12,13,14,15,16,17,18})s[i]=u[0];
            double* state=cut+19*(b*W+w);
            rollout(1,L,1,1,s,p,u,&zero,tr,state,q);
            Bank bank;
            bool valid=init(bank,p,u[0]);
            auto hh=past+(b*W+w)*24*HD;
            auto sw=switches+(b*W+w)*4;
            for(int j=0;j<L;j++){
                int last=bank[0].flags;
                for(auto& d:bank)d.tick(u,j);
                auto v=hh+(j/10)*HD;
                record(bank,last,v);
                sw[0]+=bool(bank[0].flags&1); sw[1]+=bool(bank[0].flags&2);
                int src=j-int(std::nearbyint(h[8*j+3]*1000.));
                if(h[8*j+4]==0. && src>=0){
                    const double e=(tr[src*9]-h[8*j+1])/.0006;
                    const double i=(tr[src*9+1]-h[8*j+5])/.08;
                    v[14]+=std::log1p(e*e+i*i);
                }
            }
            if(std::abs(bank[0].x-state[6])>1.e-10 || std::abs(bank[0].speed-state[7])>1.e-8)return -1;
            for(int j=0;j<24;j++){
                auto v=hh+j*HD;
                for(int k=0;k<2;k++){
                    const double norm=std::sqrt(v[6+k*2]*v[7+k*2]);
                    v[12+k]=norm>1.e-12?v[12+k]/norm:0.;
                }
                for(int k=0;k<6;k++)v[k]/=10.;
                for(int k=6;k<12;k++)v[k]=std::log1p(std::sqrt(v[k]*.1));
                v[14]/=10.;v[15]=valid;
            }
            Bank hold=bank;
            double ref[T][J]{};
            for(int t=0;t<T;t++){
                u[L+t]=u[L-1];
                for(int r=0;r<J;r++){
                    hold[r].tick(u,L+t);
                    ref[t][r]=hold[r].x;
                }
            }
            double future[A*T*9],final[A*19],out[A*T];
            rollout(1,T,A,1,state,p,plan+b*A*T,gains+b*A,future,final,out);
            for(int j=0;j<A;j++){
                Bank branch=bank;
                double held=state[16];
                for(int t=0;t<T;t++){
                    const int k=j*T+t;
                    auto row=future+k*9;
                    double cmd=plan[b*A*T+k],gain=gains[b*A+j];
                    if(gain!=0.){
                        if(t%17==0)held=clip(cmd+gain*(cmd-(t?future[(k-1)*9]:state[15])),.34);
                        cmd=held;
                    }
                    u[L+t]=cmd;
                    int prev=branch[0].flags;
                    for(auto& d:branch)d.tick(u,L+t);
                    int active=branch[0].flags;
                    sw[2]+=bool(active&1);sw[3]+=bool(active&2);
                    if(t%stride)continue;
                    auto dest=demand+((b*A+j)*(T/stride)+t/stride)*FD;
                    // Contrast of *drive sensitivity*, comparing this candidate with last-command hold.
                    double response=branch[0].x-ref[t][0];
                    for(int r=1;r<J;r++){
                        double gap=(branch[r].x-ref[t][r])-response;
                        dest[r-1]+=gap*gap*1.e6/W;
                    }
                    dest[6]+=bool(active&1)/double(W);
                    dest[7]+=bool(active&2)/double(W);
                    dest[8]+=(active==3)/double(W);
                    dest[9]+=(prev!=active)/double(W);
                    dest[10]+=std::abs(response)*10./W;
                    dest[11]+=std::abs(branch[0].speed)/10./W;
                    auto y=prediction+(((b*W+w)*A+j)*(T/stride)+t/stride)*3;
                    double twist=row[0]-row[2],eng=p[6]>0?std::tanh(twist/p[6]):1.;
                    y[0]=out[k];y[1]=row[1];y[2]=160.*(twist-p[6]*eng)+.28*eng*eng*(row[5]-row[8]);
                }
                if(std::abs(branch[0].x-final[j*19+6])>1.e-9 ||
                   std::abs(branch[0].speed-final[j*19+7])>1.e-8)return -2;
            }
            sw[0]/=L;sw[1]/=L;sw[2]/=T*A;sw[3]/=T*A;
        }
        for(int k=0;k<A*(T/stride);k++){
            auto v=demand+(b*A*(T/stride)+k)*FD;
            for(int i=0;i<6;i++)v[i]=std::log1p(std::sqrt(v[i]));
        }
    }
    return 0;
}
}
