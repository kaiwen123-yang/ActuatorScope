// P31. Hardware-free, two independent integrators: P11 hypotheses and P19 reference.
// Predictor functions take only the belief, known reference, and received samples.
#include "p11_step.cpp"
#include "p19_reference.cpp"
#include <array>
#include <chrono>
namespace m31 {
constexpr int H=17,N=200,M=68,K=8,A=7,F=24,HID=32;
constexpr double off[A]={0.,-.024,.024,-.055,.055,-.094,.094};
using Worlds=std::array<double,K*19>;
using W=std::array<double,K>;
struct Observer {
    Worlds states;
    W w,initial;
    double sensed[N][2]{},model[N][K][2]{};
    void correct(int src){
        if(src<0)return;
        double sum=0.;
        for(int k=0;k<K;++k){
            const double dq=(sensed[src][0]-model[src][k][0])/.003;
            const double di=(sensed[src][1]-model[src][k][1])/.15;
            w[k]=(.88*w[k]+.12*initial[k])/std::sqrt(1.+dq*dq+di*di);
            sum+=w[k];
        }
        for(double &a:w)a/=sum;
    }
};
struct Perf {
    double ss=0.,peak=0.,moment=0.,sat=0.,worst=0.;
    int n=0;
    void append(double error,double i,double shaft,double clipped){
        ++n;ss+=error*error;peak=std::max(peak,std::abs(i));
        moment=std::max(moment,std::abs(shaft));sat+=clipped;worst=std::max(worst,std::abs(error));
    }
    double rms()const{return 1000.*std::sqrt(ss/n);}
    double score()const{return rms()+2.*peak+2.*moment+10.*sat/n;}
    void save(double *out)const{
        out[0]=score();out[1]=rms();out[2]=peak;out[3]=moment;out[4]=sat/n;out[5]=worst*1000.;
    }
};
struct SimState {
    Observer obs;
    double plant[19];
    int last=0;
};
struct Oracle {
    const double *par,*mech,*load;
};
struct Input {
    const double *par,*ref;
};
struct Moves {
    double data[A][F]{};
    int base=0;
};
struct Scratch {
    double u[K*A*M],g[K*A]{},tr[K*A*M*9],end[K*A*19],q[K*A*M];
};
static inline int argmin(const double* a){
    int id=0;for(int j=1;j<A;j++)if(a[j]<a[id]-1.e-6)id=j;return id;
}
static inline double torque(const double *r,double gap){
    double d=r[0]-r[2],g=gap>0?std::tanh(d/gap):1.;
    return 160.*(d-gap*g)+.28*g*g*(r[5]-r[8]);
}
// Feature 0 is the original 68 ms planning cost. 1 and 2 are 51/17 ms reference-tail costs.
Moves forecast(Scratch& z,const Input& in,const Observer& obs,int step,int last,int look=M){
    const int t=step*H,n=std::min(N-t,look);
    for(int k=0;k<K;k++)for(int a=0;a<A;a++)for(int j=0;j<n;j++)
        z.u[(k*A+a)*n+j]=in.ref[t+j/H*H]+(j<H?off[a]:0.);
    rollout(K,n,A,1,obs.states.data(),in.par,z.u,z.g,z.tr,z.end,z.q);
    Moves m;double cost[K][A],three[K][A],one[K][A],scores[A]{};
    double entropy=0.;
    for(double w:obs.w)entropy-=w*std::log(std::max(w,1.e-20));
    for(int a=0;a<A;a++){
        double* f=m.data[a];double worst=0.,best=1.e30;
        for(int k=0;k<K;k++){
            const double w=obs.w[k];
            Perf v;
            double error=0.,vv=0.;
            for(int j=0;j<n;j++){
                const int l=(k*A+a)*n+j;
                auto r=z.tr+9*l;
                error=z.q[l]-in.ref[t+j];
                vv=r[8];
                v.append(error,r[1],torque(r,in.par[16*k+6]),std::abs(r[3])>r[4]);
                if(j==std::min(H,n)-1)one[k][a]=v.score();
                if(j==std::min(3*H,n)-1)three[k][a]=v.score();
            }
            cost[k][a]=v.score();
            f[0]+=w*v.score();f[1]+=w*three[k][a];f[2]+=w*one[k][a];
            f[3]+=w*v.rms();f[4]+=w*v.peak;f[5]+=w*v.moment;f[6]+=w*v.sat/n;
            f[7]+=w*error*1000.;f[8]+=w*vv;f[9]+=w*1000.*v.worst;
            best=std::min(best,cost[k][a]);worst=std::max(worst,cost[k][a]);
        }
        f[10]=best;f[11]=worst;f[12]=entropy;f[13]=1000.*off[a];
        f[14]=1000.*(off[a]-off[last]);f[15]=step;f[16]=(in.ref[t+n-1]-in.ref[t])*1000.;
        scores[a]=f[0];
    }
    m.base=argmin(scores);
    for(int a=0;a<A;a++){
        double *f=m.data[a];double md=f[0]-scores[m.base];
        for(int k=0;k<K;k++){
            const double w=obs.w[k],delta=cost[k][a]-cost[k][m.base];
            f[17]+=w*(delta-md)*(delta-md);f[18]+=w*(delta< -1.e-6);f[19]+=w*(delta>1.);
            f[20]+=w*std::max(0.,delta);f[21]+=w*std::max(0.,-delta);
            f[22]+=w*std::abs(three[k][a]-three[k][m.base]);
            f[23]+=w*std::abs(one[k][a]-one[k][m.base]);
        }
        f[17]=std::sqrt(f[17]);
    }
    return m;
}

// Split the transition into a prediction and a plant step. Only received q and Iq
// can reach the observer, indexed by the actual source tick.
void predict_step(Observer& obs,const Input& in,int t,int n,int a){
    double u[H*K],g[K]{},tr[H*K*9],end[19*K],q[H*K];
    std::fill_n(u,K*n,in.ref[t]+off[a]);
    rollout(K,n,1,1,obs.states.data(),in.par,u,g,tr,end,q);
    std::copy_n(end,19*K,obs.states.data());
    for(int j=0;j<n;j++)for(int k=0;k<K;k++){
        auto r=tr+9*(k*n+j);
        obs.model[t+j][k][0]=r[0];obs.model[t+j][k][1]=r[1];
    }
}
void act(SimState& s,const Input& in,const Oracle& real,int step,int a,Perf& v){
    int t=step*H,n=std::min(H,N-t);
    predict_step(s.obs,in,t,n,a);
    double u[H],g=0.,y[6*H],end[19],aux[5*H];
    std::fill_n(u,n,in.ref[t]+off[a]);
    digital19(1,n,1,64,s.plant,real.par,real.mech,real.load+t,u,&g,y,end,aux);
    std::copy_n(end,19,s.plant);
    const double quant=0.0002908882086657216;
    for(int l=0;l<n;l++){
        v.append(y[6*l+4]-in.ref[t+l],y[6*l+2],y[6*l+3],aux[5*l+2]);
        s.obs.sensed[t+l][0]=std::round(y[6*l]/quant)*quant;
        s.obs.sensed[t+l][1]=std::round(y[6*l+2]*100.)*.01;
    }
    s.last=a;
}
void start(SimState& s,int i,const double* state,const double* weights,const double* plant){
    std::copy_n(state+i*K*19,K*19,s.obs.states.data());
    std::copy_n(weights+i*K,K,s.obs.w.data());s.obs.initial=s.obs.w;
    std::copy_n(plant+i*19,19,s.plant);
}
#define PARAMS const double* state,const double* par,const double* weights,const double* reference, const double* plant,const double* truep,const double* mech,const double* load
// At three reached decision states, compare seven forced first actions with the
// same receding policy on steps +1 and +2. The actual prefix follows base.
extern "C" void labels31(int n,int age,PARAMS,double* feat,double* target,int* picks){
    Scratch scratch;
    for(int i=0;i<n;i++){
        SimState s{};start(s,i,state,weights,plant);
        Input in{par+i*K*16,reference+i*N};
        Oracle real{truep+16*i,mech+4*i,load+N*i};
        Perf prefix;
        for(int step=0;step<=8;step++){
            if(step)s.obs.correct(step*H-age);
            Moves m=forecast(scratch,in,s.obs,step,s.last);
            if(step%4==0){
                const int r=i*3+step/4;
                for(int a=0;a<A;a++){
                    SimState fork=s;Perf cost;
                    std::copy_n(m.data[a],F,feat+(r*A+a)*F);
                    act(fork,in,real,step,a,cost);
                    double* out=target+(r*A+a)*8;
                    out[0]=cost.score();out[1]=cost.rms();
                    for(int j=1;j<=2;j++){
                        fork.obs.correct((step+j)*H-age);
                        auto p=forecast(scratch,in,fork.obs,step+j,fork.last);
                        act(fork,in,real,step+j,p.base,cost);
                    }
                    cost.save(out+2);
                }
                picks[r]=m.base;
            }
            act(s,in,real,step,m.base,prefix);
        }
    }
}
#undef PARAMS
} // namespace
