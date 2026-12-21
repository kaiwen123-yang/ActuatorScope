// Offline replay API. This code has no device or CAN interface. One context per 200 ms task.
#include "p31_control.cpp"
namespace m31 {
struct Stream {
    Observer obs{};
    double par[K*16],ref[N],net[NET],cut;
    int method,step=0,last=0,received=-1;
    Scratch scratch;
};
extern "C" Stream* begin31(int method,double cutoff,const double* state,const double* par,
    const double* weights,const double* ref,const double* net){
    auto* s=new Stream;
    s->method=method;s->cut=cutoff;
    std::copy_n(state,K*19,s->obs.states.data());
    std::copy_n(par,K*16,s->par);
    std::copy_n(weights,K,s->obs.w.data());s->obs.initial=s->obs.w;
    std::copy_n(ref,N,s->ref);std::copy_n(net,NET,s->net);
    return s;
}
extern "C" int advance31(Stream* s,int source,double q,double iq,double* output){
    if(!s||s->step>=12)return -1;
    const int t=s->step*H;
    if(source < -1||source>=t||!std::isfinite(q)||!std::isfinite(iq))return -2;
    Input in{s->par,s->ref};
    if(t)predict_step(s->obs,in,t-H,H,s->last);
    const bool fresh=source>s->received;
    if(fresh){
        s->obs.sensed[source][0]=q;s->obs.sensed[source][1]=iq;
        s->obs.correct(source);s->received=source;
    }
    auto moves=forecast(s->scratch,in,s->obs,s->step,s->last);
    int action=policy(moves,s->step,s->net,s->cut,s->method);
    output[0]=s->ref[t]+off[action];output[1]=moves.base;output[2]=fresh;
    for(int a=0;a<A;a++){
        output[3+a]=moves.data[a][0];output[10+a]=moves.data[a][4];output[17+a]=moves.data[a][5];
    }
    std::copy_n(s->obs.w.data(),K,output+24);
    s->last=action;s->step++;
    return action;
}
extern "C" void end31(Stream* state){delete state;}
}
