// P30 single-axis receding horizon. Simulated plant and predictor have distinct states.
#include "p11_step.cpp"
#include "p19_reference.cpp"
#include <array>
namespace effort30 {
constexpr int T=200,K=8,A=7;
constexpr double du[A]={0.,-.024,.024,-.055,.055,-.094,.094};
using States=std::array<double,K*19>;
using Belief=std::array<double,K>;
struct Observations {
    double q[T]{},iq[T]{}, qm[T][K]{},im[T][K]{};
    void posterior(int source,const Belief& original,Belief& w) const {
        if(source<0)return;
        double norm=0.;
        for(int j=0;j<K;j++){
            double e=(q[source]-qm[source][j])/.003;
            double f=(iq[source]-im[source][j])/.15;
            w[j]=(.88*w[j]+.12*original[j])/std::sqrt(1.+e*e+f*f);
            norm+=w[j];
        }
        for(auto &v:w)v/=norm;
    }
};

// The predictor has no argument for true plant parameters, hidden state, or future telemetry.
int choose(int t,int hold,const double* ref,const double* p,const States& x,const Belief& w,int method) {
    int n=T-t;
    double u[K*A*T],g[K*A]{},ends[K*A*19],q[K*A*T];
    for(int k=0;k<K;k++)for(int a=0;a<A;a++)for(int j=0;j<n;j++){
        u[(k*A+a)*n+j]=ref[t+(j/hold)*hold]+(j<hold?du[a]:0.);
    }
    double trace[K*A*T*9];
    rollout(K,n,A,1,x.data(),p,u,g,trace,ends,q);
    double best=1.e99;
    int id=0;
    for(int a=0;a<A;a++){
        double score=0.;
        if(method!=3) {
            for(int k=0;k<K;k++){
                double ss=0.;
                for(int j=0;j<n;j++){
                    double e=q[(k*A+a)*n+j]-ref[t+j];ss+=e*e;
                }
                double peak=0.,fraction=0.;
                for(int j=0;j<n;j++){
                    auto r=trace+9*((k*A+a)*n+j);
                    peak=std::max(peak,std::abs(r[1]));
                    fraction+=std::abs(r[3])>r[4];
                }
                double penal=0.;
                if(method==5||method==9)penal+=2.*peak;
                if(method==6)penal+=8.*peak;
                if(method==7||method==9)penal+=10.*fraction/n;
                if(method==8)penal+=40.*fraction/n;
                score+=w[k]*(std::sqrt(ss/n)+.001*penal);
            }
        } else {
            double ss=0.;
            for(int j=0;j<n;j++){
                double pred=0.;
                for(int k=0;k<K;k++)pred+=w[k]*q[(k*A+a)*n+j];
                double e=pred-ref[t+j];ss+=e*e;
            }
            score=std::sqrt(ss/n);
        }
        // Deterministic ties favor action zero. Scale is radians.
        if(score<best-1.e-9){best=score;id=a;}
    }
    return id;
}

extern "C" void effort30(int n,int hold,int age,int method,
      const double *state,const double *par,const double *weight,const double *reference,
      const double *init,const double *truep,const double *mech,const double *ext,
      double *summary,unsigned char *actions){
    for(int i=0;i<n;i++){
        const double* mpar=par+K*16*i;
        const double* ref=reference+T*i;
        States x{};
        std::copy_n(state+K*19*i,K*19,x.data());
        Belief w{};std::copy_n(weight+i*K,K,w.data());
        const Belief prior=w;
        Observations sensor;
        double real[19];std::copy_n(init+19*i,19,real);
        double sse=0.,maxerr=0.,iq=0.,tau=0.,active=0.,nonzero=0.,moves=0.,last=0.;
        for(int t=0,step=0;t<T;t+=hold,step++){
            int len=std::min(hold,T-t);
            if(method>=3 && t>0)sensor.posterior(t-age,prior,w);
            // 0 reference; 1 first pulse only; 2 repeated frozen posterior;
            // 3 repeated mean trajectory; 4 repeated expected cost.
            int a=0;
            if(method>1 || (method==1 && t==0))a=choose(t,hold,ref,mpar,x,w,method);
            actions[i*12+step]=static_cast<unsigned char>(a);
            nonzero+=(a!=0);if(t)moves+=(a!=last);last=a;
            double u[K*T],g[K]{},out[K*T*9],ends[K*19],qm[K*T];
            std::fill_n(u,K*len,ref[t]+du[a]);
            rollout(K,len,1,1,x.data(),mpar,u,g,out,ends,qm);
            std::copy_n(ends,19*K,x.data());
            // Only here is the chosen command applied to the separate simulated plant.
            double y[6*T],z[19],aux[5*T];
            digital19(1,len,1,64,real,truep+16*i,mech+4*i,ext+i*T+t,u,g,y,z,aux);
            std::copy_n(z,19,real);
            constexpr double dq=0.0002908882086657216;
            for(int l=0;l<len;l++){
                int j=t+l;
                double e=y[l*6+4]-ref[j];
                sse+=e*e;maxerr=std::max(maxerr,std::abs(e));
                iq=std::max(iq,std::abs(y[l*6+2]));
                tau=std::max(tau,std::abs(y[l*6+3]));
                active+=aux[l*5+2];
                sensor.q[j]=std::round(y[l*6]/dq)*dq;
                sensor.iq[j]=std::round(y[l*6+2]*100.)*.01;
                for(int k=0;k<K;k++){
                    sensor.qm[j][k]=out[(k*len+l)*9];
                    sensor.im[j][k]=out[(k*len+l)*9+1];
                }
            }
        }
        double *r=summary+7*i;
        r[0]=1000.*std::sqrt(sse/T);r[1]=maxerr*1000.;r[2]=iq;r[3]=tau;
        r[4]=active/T;r[5]=nonzero;r[6]=moves;
    }
}
}
