// Analysis of frozen P32 policies. Only observer/received samples enter the decision.
namespace m31 {
static_assert(H==20&&COUNT==10);
struct Arrival33 {Worlds saved;int at=0;double command[N]{};};
static void advance33(Worlds& state,const Input& in,const double* cmd,int lo,int hi,Observer* output){
    int n=hi-lo;if(n==0)return;
    double u[N*K],g[K]{},tr[N*K*9],end[K*19],q[N*K];
    for(int k=0;k<K;k++)std::copy_n(cmd+lo,n,u+k*n);
    rollout(K,n,1,1,state.data(),in.par,u,g,tr,end,q);
    std::copy_n(end,19*K,state.data());
    if(output)for(int j=0;j<n;j++)for(int k=0;k<K;k++){
        output->model[lo+j][k][0]=tr[(k*n+j)*9];
        output->model[lo+j][k][1]=tr[(k*n+j)*9+1];
    }
}
static double limit33(double v,double bound){return std::max(-bound,std::min(bound,v));}
static bool ingest33(SimState& s,Past& p,const Input& in,Arrival33& h,int src,int t,int update){
    if(src<=p.received)return true;
    observe(s,p,in,src);
    if(update==1)s.obs.w=s.obs.initial;
    if(update==2){
        advance33(h.saved,in,h.command,h.at,src,nullptr);h.at=src;
        for(int k=0;k<K;k++){
            double* r=h.saved.data()+k*19;
            if(std::abs(r[0]-s.obs.model[src][k][0])>1e-8||std::abs(r[4]-s.obs.model[src][k][1])>1e-8)return false;
            double dq=.15*limit33(s.obs.sensed[src][0]-r[0],.02);
            r[0]+=dq;r[2]+=dq;
            r[4]+=.25*limit33(s.obs.sensed[src][1]-r[4],.8);
        }
        s.obs.states=h.saved;advance33(s.obs.states,in,h.command,src,t,&s.obs);
    }
    return true;
}
// Inputs to this helper are already simulated. No return path to the policy.
static void diagnostic33(const SimState& s,const Moves& m,double* v){
    double q=0.,rot=0.,i=0.,drift=0.;
    for(int k=0;k<K;k++){
        double w=s.obs.w[k];
        q+=w*s.obs.states[19*k+2];rot+=w*s.obs.states[19*k];i+=w*s.obs.states[19*k+4];
        drift+=std::abs(w-s.obs.initial[k]);
    }
    v[0]=1000.*std::abs(q-s.plant[2]);v[1]=1000.*std::abs(rot-s.plant[0]);
    v[2]=std::abs(i-s.plant[4]);v[3]=.5*drift;
    double second=1.e30;
    for(int a=0;a<A;a++)if(a!=m.base)second=std::min(second,m.data[a][0]);
    v[4]=std::max(0.,second-m.data[m.base][0]);
}
extern "C" int trace33(int n,int update,double th,double cut,const double* inc,const double* net,
      const double* state,const double* par,const double* weights,const double* ref,
      const double* plant,const double* truep,const double* mech,const double* load,
      const int* source,const int* prescribed,double* result,unsigned char* choices,
      double* diag,double* post){
    Scratch z;
    for(int i=0;i<n;i++){
        SimState s{};start(s,i,state,weights,plant);
        Input in{par+i*K*16,ref+i*N};Oracle real{truep+16*i,mech+4*i,load+N*i};
        Past p;p.command=in.ref[0];Perf cost;bool changed=false;
        Arrival33 h;h.saved=s.obs.states;
        for(int j=0;j<COUNT;j++){
            const int u=i*COUNT+j,t=j*H;
            if(!ingest33(s,p,in,h,source[u],t,update))return -1;
            auto m=forecast(z,in,s.obs,j,s.last);
            int a=policy(m,j,inc,th,7);
            if(!changed&&t+3*H<=N){
                double x[A*D32];features32(m,p,in,t,x);
                auto d=value32(x,a,net);
                if(d.value<cut){a=d.id;changed=true;}
            }
            choices[u]=a;
            diagnostic33(s,m,diag+u*5);
            std::copy_n(s.obs.w.data(),K,post+u*K);
            int applied=prescribed[u]<0?a:prescribed[u];
            std::fill_n(h.command+t,H,in.ref[t]+off[applied]);
            issued(s,p,in,real,j,applied,cost);
        }
        cost.save(result+i*6);
    }
    return 0;
}
}
