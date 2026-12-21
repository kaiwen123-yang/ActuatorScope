// Compiled once for each period after the verified P31 simulator and hold routine.
namespace m31 {
constexpr int COUNT=(N+H-1)/H, D32=32;
struct Past {
    int received=-1,miss=0,count=0;
    double imax=0.,sum=0.,command=0.;
};
inline void observe(SimState& s,Past& h,const Input& in,int src){
    if(src<=h.received)return;
    h.received=src;s.obs.correct(src);
    h.imax=std::max(h.imax,std::abs(s.obs.sensed[src][1]));
    double e=1000.*(s.obs.sensed[src][0]-in.ref[src]);
    h.sum+=e*e;h.count++;
}
inline void features32(const Moves& m,const Past& p,const Input& in,int t,double* out){
    for(int a=0;a<A;a++){
        double *r=out+D32*a;
        std::copy_n(m.data[a],F,r);
        r[24]=p.imax;r[25]=std::sqrt(p.sum/std::max(p.count,1));
        r[26]=p.received<0?-1:t-p.received;r[27]=p.miss;r[28]=H;
        r[29]=N-t;r[30]=(in.ref[t]+off[a]-p.command)*1000.;
        r[31]=std::max(0.,m.data[a][4]-p.imax);
    }
}
inline void combine(Perf& total,const Perf& part){
    total.ss+=part.ss;total.n+=part.n;total.peak=std::max(total.peak,part.peak);
    total.moment=std::max(total.moment,part.moment);total.sat+=part.sat;
    total.worst=std::max(total.worst,part.worst);
}
inline void issued(SimState& s,Past& h,const Input& in,const Oracle& real,int step,int pick,Perf& v){
    if(pick==7){hold(s,in,real,step,h.command,v);h.miss++;}
    else{h.command=in.ref[step*H]+off[pick];act(s,in,real,step,pick,v);}
}
extern "C" void forks32(int n,double cut,const double *net,
    const double* state,const double* par,const double* weights,const double* ref,
    const double* plant,const double* truep,const double* mech,const double* load,
    const int* source,const unsigned char* late,const int* cuts,
    double* x,double* y,unsigned char* anchor,unsigned char* choices,double* executed){
    Scratch z;
    for(int i=0;i<n;i++){
        SimState s{};start(s,i,state,weights,plant);
        Input in{par+i*K*16,ref+i*N};Oracle real{truep+16*i,mech+4*i,load+N*i};
        Past p;p.command=in.ref[0];Perf prefix;
        const int* src=source+COUNT*i;
        const auto* drop=late+COUNT*i;
        for(int j=0;j<COUNT;j++){
            observe(s,p,in,src[j]);
            int action=7;
            if(!drop[j]){
                auto m=forecast(z,in,s.obs,j,s.last);
                action=policy(m,j,net,cut,7);
                for(int c=0;c<2;c++)if(j==cuts[2*i+c]){
                    int r=2*i+c;
                    features32(m,p,in,j*H,x+r*A*D32);
                    anchor[r]=action;
                    for(int a=0;a<A;a++){
                        SimState b=s;Past h=p;Perf tail;double* v=y+(r*A+a)*3;
                        for(int l=j;l<COUNT;l++){
                            int pick=a;
                            if(l>j){
                                observe(b,h,in,src[l]);
                                pick=drop[l]?7:policy(forecast(z,in,b.obs,l,b.last),l,net,cut,7);
                            }
                            issued(b,h,in,real,l,pick,tail);
                            if(l==j+2)v[0]=tail.score();
                            if(l==j+5||l==COUNT-1&&l<j+5)v[1]=tail.score();
                        }
                        combine(tail,prefix);v[2]=tail.score();
                    }
                }
            }
            issued(s,p,in,real,j,action,prefix);
            choices[i*COUNT+j]=action;
        }
        executed[i]=prefix.score();
    }
}
}
