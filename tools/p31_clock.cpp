// Offline drop-and-hold stress. All strategies share exogenous source ticks and miss masks.
#include "p31_control.cpp"
namespace m31 {
// Use the held absolute command, and account errors against the original reference.
static void hold(SimState& s,const Input& in,const Oracle& real,int j,double command,Perf& cost){
    int t=j*H,n=std::min(H,N-t);
    double fake[N]{};fake[t]=command;
    predict_step(s.obs,Input{in.par,fake},t,n,0);
    double u[H],g=0.,y[6*H],end[19],aux[5*H];
    std::fill_n(u,n,command);
    digital19(1,n,1,64,s.plant,real.par,real.mech,real.load+t,u,&g,y,end,aux);
    std::copy_n(end,19,s.plant);
    const double q=0.0002908882086657216;
    for(int h=0;h<n;h++){
        cost.append(y[6*h+4]-in.ref[t+h],y[6*h+2],y[6*h+3],aux[5*h+2]);
        s.obs.sensed[t+h][0]=std::round(y[6*h]/q)*q;
        s.obs.sensed[t+h][1]=std::round(y[6*h+2]*100.)*.01;
    }
}

extern "C" void hold31(int n,int method,int wait,double cut,const double* net,
         const double* state,const double* par,const double* weights,const double* reference,
         const double* plant,const double* truep,const double* mech,const double* load,
         const int* src,const unsigned char* missed,double* results,unsigned char* ids,unsigned char* anchor){
    Scratch z;
    for(int i=0;i<n;i++){
        SimState s{};start(s,i,state,weights,plant);
        Input in{par+i*K*16,reference+i*N};Oracle real{truep+16*i,mech+4*i,load+N*i};
        Perf cost;int received=-1,next=0;
        double current=in.ref[0];
        for(int j=0;j<12;j++){
            const int pos=12*i+j;
            if(src[pos]>received){received=src[pos];s.obs.correct(received);}
            if(missed[pos]){
                // Only issued choices can start a refractory period. The last
                // offset ID still refers to the last actually issued decision.
                ids[pos]=anchor[pos]=7;
                hold(s,in,real,j,current,cost);
                continue;
            }
            auto m=forecast(z,in,s.obs,j,s.last);
            int a=j<next?m.base:policy(m,j,net,cut,method);
            if(a!=m.base)next=j+1+wait;
            ids[pos]=a;anchor[pos]=m.base;
            current=in.ref[j*H]+off[a];
            act(s,in,real,j,a,cost);
        }
        cost.save(results+i*6);
    }
}
}
