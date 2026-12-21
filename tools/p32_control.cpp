// Appended to the registered P32 fork engine. Keep hidden state outside decide().
namespace m31 {
constexpr int WIDTH32=48, PACK32=3395;
static Decision value32(const double* r,int a0,const double* net){
    const double *mu=net,*sd=net+64,*weights=sd+64,*bias=weights+64*WIDTH32;
    const double *last=bias+WIDTH32,*offset=last+3*WIDTH32;
    Decision best{-1,1e40};
    double base[D32];
    for(int j=0;j<D32;j++)base[j]=std::asinh(r[D32*a0+j]);
    for(int a=0;a<A;a++)if(a!=a0){
        double x[64],hidden[WIDTH32],out[3];
        for(int j=0;j<D32;j++){
            double t=std::asinh(r[a*D32+j]);
            x[j]=clip6((t-mu[j])/sd[j]);
            x[j+D32]=clip6((t-base[j]-mu[j+D32])/sd[j+D32]);
        }
        for(int i=0;i<WIDTH32;i++){
            double v=bias[i];
            for(int j=0;j<64;j++)v+=weights[i*64+j]*x[j];
            hidden[i]=std::tanh(v);
        }
        for(int i=0;i<3;i++){
            out[i]=offset[i];
            for(int j=0;j<WIDTH32;j++)out[i]+=last[i*WIDTH32+j]*hidden[j];
        }
        double cost=out[0]+.22*(std::max(out[1],0.)+std::log1p(std::exp(-std::abs(out[1]))))+.20/(1.+std::exp(-out[2]));
        if(cost<best.value)best={a,cost};
    }
    return best;
}
extern "C" void values32(int n,const double* net,const double* inputs,const int* anchor,int* pick,double* score){
    for(int i=0;i<n;i++){
        Decision d=value32(inputs+i*A*D32,anchor[i],net);
        pick[i]=d.id;score[i]=d.value;
    }
}
struct Rule32 {
    int kind;
    double th,cut;
    const double *inc,*net;
};
struct Pick32 {int id,anchor;};
static Pick32 decide(Scratch& z,const Observer& obs,const Past& p,const Input& in,
                    const Rule32& rule,int j,int last,int changed){
    auto m=forecast(z,in,obs,j,last);
    if(rule.kind==0)return {m.base,m.base};
    int anchor=policy(m,j,rule.inc,rule.th,7);
    if(rule.kind==1||j*H+3*H>N||(rule.kind==2&&changed))return {anchor,anchor};
    double features[A*D32];features32(m,p,in,j*H,features);
    Decision d=value32(features,anchor,rule.net);
    return {d.value<rule.cut?d.id:anchor,anchor};
}
extern "C" void roll32(int n,int kind,double th,double cut,const double* inc,const double* net,
    const double* state,const double* par,const double* weights,const double* ref,
    const double* plant,const double* truep,const double* mech,const double* load,
    const int* source,const unsigned char* late,const int* force,
    double* result,unsigned char* ids,unsigned char* anchors){
    Scratch z;Rule32 rule{kind,th,cut,inc,net};
    for(int i=0;i<n;i++){
        SimState s{};start(s,i,state,weights,plant);
        Input in{par+i*K*16,ref+i*N};Oracle real{truep+16*i,mech+4*i,load+N*i};
        Past p;p.command=in.ref[0];Perf cost;int changes=0;
        for(int j=0;j<COUNT;j++){
            int idx=i*COUNT+j;
            observe(s,p,in,source[idx]);
            Pick32 v{7,7};
            if(!late[idx]){
                v=decide(z,s.obs,p,in,rule,j,s.last,changes);
                if(j==force[i*2])v.id=force[i*2+1];
            }
            ids[idx]=v.id;anchors[idx]=v.anchor;
            changes+=v.id!=v.anchor;
            issued(s,p,in,real,j,v.id,cost);
        }
        cost.save(result+i*6);
    }
}
// Hot loop never receives a simulator state, future feedback or true parameter.
struct Live32 {
    SimState model{};
    Past past;
    int j=0,changed=0;
    double par[16*K],ref[N],inc[NET],net[PACK32];
    Rule32 rule;
    Scratch z;
};
extern "C" Live32* begin32(int kind,double th,double cut,const double* inc,const double* net,
          const double* state,const double* par,const double* w,const double* ref){
    Live32* s=new Live32;
    std::copy_n(state,K*19,s->model.obs.states.data());
    std::copy_n(w,K,s->model.obs.w.data());s->model.obs.initial=s->model.obs.w;
    std::copy_n(par,K*16,s->par);std::copy_n(ref,N,s->ref);
    std::copy_n(inc,NET,s->inc);std::copy_n(net,PACK32,s->net);
    s->past.command=s->ref[0];s->rule={kind,th,cut,s->inc,s->net};
    return s;
}
extern "C" int tick32(Live32* s,int src,double q,double iq,double* out){
    if(!s||s->j>=COUNT||src>=s->j*H||src< -1||!std::isfinite(q)||!std::isfinite(iq))return -1;
    Input in{s->par,s->ref};
    auto& m=s->model;int t=s->j*H;
    if(t)predict_step(m.obs,in,t-H,H,m.last);
    bool fresh=src>s->past.received;
    if(fresh){m.obs.sensed[src][0]=q;m.obs.sensed[src][1]=iq;}
    observe(m,s->past,in,src);
    auto pick=decide(s->z,m.obs,s->past,in,s->rule,s->j,m.last,s->changed);
    s->changed+=pick.id!=pick.anchor;
    s->past.command=s->ref[t]+off[pick.id];
    m.last=pick.id;s->j++;
    out[0]=s->past.command;out[1]=pick.anchor;out[2]=fresh;
    return pick.id;
}
extern "C" void end32(Live32* s){delete s;}
}
