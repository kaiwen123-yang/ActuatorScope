// 20 ms hardware-free streaming decision. The context never sees hidden plant values.
namespace m31 {
constexpr int TAIL33=68*2+68*32+32+32*3+3;
static double probability_cost33(const double* feature,const double* net){
    const double* sd=net+68;const double* w=sd+68;
    const double* b=w+68*32;const double* out=b+32;const double* bias=out+96;
    double x[68],h[32],r[3];
    for(int i=0;i<68;i++)x[i]=clip6((double(float(feature[i]))-net[i])/sd[i]);
    for(int j=0;j<32;j++){
        double v=b[j];for(int i=0;i<68;i++)v+=w[68*j+i]*x[i];
        h[j]=std::tanh(v);
    }
    for(int j=0;j<3;j++){
        double v=bias[j];for(int i=0;i<32;i++)v+=out[j*32+i]*h[i];r[j]=v;
    }
    return r[0]+.65*(std::max(0.,r[1])+std::log1p(std::exp(-std::abs(r[1]))))+.35/(1.+std::exp(-r[2]));
}

struct Stream33{
    Observer obs{};Past p;Scratch z;
    double par[K*16],ref[N],inc[NET],six[PACK32],risk[TAIL33],th,cut,veto;
    int last=0,step=0,seen=0;
};
extern "C" Stream33* init33(double th,double cut,double veto,const double* state,const double* par,
           const double* w,const double* ref,const double* inc,const double* six,const double* risk){
    auto* s=new Stream33;
    std::copy_n(state,19*K,s->obs.states.data());std::copy_n(w,K,s->obs.w.data());
    s->obs.initial=s->obs.w;
    std::copy_n(par,16*K,s->par);std::copy_n(ref,N,s->ref);std::copy_n(inc,NET,s->inc);
    std::copy_n(six,PACK32,s->six);std::copy_n(risk,TAIL33,s->risk);
    s->th=th;s->cut=cut;s->veto=veto;s->p.command=ref[0];return s;
}
extern "C" int tick33(Stream33* s,int src,double q,double iq,double* y){
    if(!s||s->step>=COUNT||src>=s->step*H||src< -1||!std::isfinite(q)||!std::isfinite(iq))return -1;
    Input in{s->par,s->ref};int j=s->step,t=H*j;
    if(t)predict_step(s->obs,in,t-H,H,s->last);
    bool fresh=src>s->p.received;
    if(fresh){
        s->p.received=src;s->obs.sensed[src][0]=q;s->obs.sensed[src][1]=iq;s->obs.correct(src);
        s->p.imax=std::max(s->p.imax,std::abs(iq));s->p.count++;
        double err=1000.*(q-in.ref[src]);s->p.sum+=err*err;
    }
    auto m=forecast(s->z,in,s->obs,j,s->last);
    int a=policy(m,j,s->inc,s->th,7);
    y[0]=fresh;y[1]=a;y[2]=-1.;y[3]=0.;
    if(!s->seen&&t+3*H<=N){
        double x[A*D32];features32(m,s->p,in,t,x);
        Decision d=value32(x,a,s->six);
        if(d.value<s->cut){
            double feature[V33];at_proposal(x,a,d.id,d,s->cut,feature);
            double r=probability_cost33(feature,s->risk);
            y[2]=d.id;y[3]=r;s->seen=1;
            if(r<s->veto)a=d.id;
        }
    }
    s->p.command=in.ref[t]+off[a];s->step++;s->last=a;
    y[4]=s->p.command;y[5]=m.data[a][4];y[6]=m.data[a][5];
    return a;
}
extern "C" void end33(Stream33* s){delete s;}
}
