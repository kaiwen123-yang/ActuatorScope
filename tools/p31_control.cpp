// Action-value head and native, single-sample, held-state controller for P31.
#include "p31_core.cpp"
#include <cstdint>
namespace m31 {
constexpr int NET=48*2+48*32+32+32*3+3;
struct Decision { int id; double value; };
inline double clip6(double x){return std::max(-6.,std::min(6.,x));}
Decision propose(const Moves& m,const double* net,bool blind,bool risk){
    const double *mu=net,*sd=mu+48,*fc=sd+48,*bias=fc+48*32,*out=bias+32,*final=out+3*32;
    double anchor[F];
    for(int k=0;k<F;k++)anchor[k]=std::asinh(m.data[m.base][k]);
    auto best=Decision{-1,1.e30};
    for(int a=0;a<A;a++)if(a!=m.base){
        double x[2*F],h[HID];
        for(int k=0;k<F;k++){
            bool skip=blind&&((k>=10&&k<=12)||k>=17);
            double v=skip?0.:std::asinh(m.data[a][k]);
            x[k]=clip6((v-mu[k])/sd[k]);
            x[k+F]=clip6(((skip?0.:v-anchor[k])-mu[k+F])/sd[k+F]);
        }
        for(int i=0;i<HID;i++){
            double v=bias[i];
            for(int k=0;k<2*F;k++)v+=fc[i*2*F+k]*x[k];
            h[i]=std::tanh(v);
        }
        double r[3]{};
        for(int j=0;j<3;j++){
            r[j]=final[j];
            for(int k=0;k<HID;k++)r[j]+=out[j*HID+k]*h[k];
        }
        double score=m.data[a][0]-m.data[m.base][0]+2.5*r[0];
        if(risk)score+=.35*std::min(30.,std::exp(r[1]))+1./(1.+std::exp(-r[2]));
        if(score<best.value)best={a,score};
    }
    return best;
}

int policy(const Moves& m,int step,const double* net,double cut,int method){
    if(method<=1){
        double z[A];
        for(int a=0;a<A;a++)z[a]=m.data[a][3]+(method==1?2.*m.data[a][4]+10.*m.data[a][6]:0.);
        return argmin(z);
    }
    if(method==2||step*H+3*H>N)return m.base;
    auto pick=propose(m,net,method==7,method!=4);
    if(method==4||method==5)cut=0.;
    if(method==8)cut=-.5;
    return pick.value<cut?pick.id:m.base;
}

extern "C" void heads31(int n,int blind,int risk,const double *net,const double *data,const int *base,int *id,double *score){
    for(int i=0;i<n;i++){
        Moves m;m.base=base[i];
        for(int a=0;a<A;a++)std::copy_n(data+(i*A+a)*F,F,m.data[a]);
        auto d=propose(m,net,blind,risk);
        id[i]=d.id;score[i]=d.value;
    }
}

extern "C" void run31(int n,int age,int method,double cut,const double* net,
         const double* state,const double* par,const double* weights,const double* reference,
         const double* plant,const double* truep,const double* mech,const double* load,
         double* results,unsigned char* ids,unsigned char* base){
    Scratch scratch;
    for(int i=0;i<n;i++){
        SimState s{};start(s,i,state,weights,plant);
        Input in{par+i*K*16,reference+i*N}; Oracle real{truep+16*i,mech+4*i,load+N*i};
        Perf v;int overrides=0,changes=0,active=0;
        for(int j=0;j<12;j++){
            if(j)s.obs.correct(j*H-age);
            auto options=forecast(scratch,in,s.obs,j,s.last);
            int pick=policy(options,j,net,cut,method);
            ids[i*12+j]=pick;base[i*12+j]=options.base;
            overrides+=(pick!=options.base);changes+=(j>0&&pick!=s.last);active+=(pick!=0);
            act(s,in,real,j,pick,v);
        }
        v.save(results+i*9);
        results[i*9+6]=overrides;results[i*9+7]=changes;results[i*9+8]=active;
    }
}

// A timed step is just the work between individual feedback arrivals. Propagate
// the predictor using the previous command, update weights and select again.
// No simulated plant or future outcome is inside the timed section.
extern "C" void timing31(int n,int repeats,int age,int method,double cut,const double* net,
         const double* state,const double* par,const double* weights,const double* reference,
         const double* plant,const double* truep,const double* mech,const double* load,
         double* elapsed,unsigned char* ids){
    Scratch scratch;
    for(int r=0;r<repeats;r++)for(int i=0;i<n;i++){
        SimState replay{};start(replay,i,state,weights,plant);
        Input in{par+i*K*16,reference+i*N}; Oracle real{truep+16*i,mech+4*i,load+N*i};
        Observer obs=replay.obs;Perf v;int last=0;
        for(int j=0;j<12;j++){
            auto t0=std::chrono::steady_clock::now();
            if(j){
                predict_step(obs,in,(j-1)*H,H,last);
                int src=j*H-age;
                if(src>=0){
                    obs.sensed[src][0]=replay.obs.sensed[src][0];
                    obs.sensed[src][1]=replay.obs.sensed[src][1];
                    obs.correct(src);
                }
            }
            auto options=forecast(scratch,in,obs,j,last);
            int pick=policy(options,j,net,cut,method);
            ids[(r*n+i)*12+j]=pick;
            auto t1=std::chrono::steady_clock::now();
            elapsed[(r*n+i)*12+j]=std::chrono::duration<double,std::micro>(t1-t0).count();
            act(replay,in,real,j,pick,v);
            last=pick;
        }
    }
}
}
