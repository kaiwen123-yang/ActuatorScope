// Same-prefix short-horizon oracle. Reference post-cut outcomes are only used for scoring.
namespace m31 {
constexpr int E33=13;
struct Counter33{
    double q[A*M],cost[A];
    void score(const SimState& s,const Input& in,const Oracle& real,int t,int n){
        double cmd[A*M],gain[A]{},tr[6*A*M],end[19*A],aux[5*A*M];
        for(int a=0;a<A;a++)for(int j=0;j<n;j++)cmd[a*n+j]=in.ref[t+j/H*H]+(j<H?off[a]:0.);
        digital19(1,n,A,64,s.plant,real.par,real.mech,real.load+t,cmd,gain,tr,end,aux);
        for(int a=0;a<A;a++){
            Perf p;
            for(int j=0;j<n;j++){
                int u=a*n+j;q[u]=tr[6*u+4];
                p.append(q[u]-in.ref[t+j],tr[6*u+2],tr[6*u+3],aux[5*u+2]);
            }
            cost[a]=p.score();
        }
    }
};
static void assess33(const Counter33& actual,const Observer& obs,const Moves& m,const Scratch& z,
                     int n,int incumbent,int chosen,double* dst){
    int best=argmin(actual.cost);
    double sq=0.,ab=0.,err[A*M]{},pair=0.,margin=1.e30;
    for(int a=0;a<A;a++){
        for(int j=0;j<n;j++){
            double mean=0.;
            for(int k=0;k<K;k++)mean+=obs.w[k]*z.q[(k*A+a)*n+j];
            int t=a*n+j;double e=1000.*(mean-actual.q[t]);
            ab+=e*e;err[t]=e;
            if(a){double diff=e-err[j];sq+=diff*diff;}
        }
        if(a!=m.base)margin=std::min(margin,m.data[a][0]-m.data[m.base][0]);
        for(int b=0;b<a;b++){
            double diff=(m.data[a][0]-m.data[b][0])-(actual.cost[a]-actual.cost[b]);
            pair+=diff*diff;
        }
    }
    dst[0]=std::sqrt(sq/(6*n));dst[1]=std::sqrt(ab/(7*n));dst[2]=std::sqrt(pair/21.);
    dst[3]=actual.cost[m.base]-actual.cost[best];dst[4]=actual.cost[incumbent]-actual.cost[best];
    dst[5]=actual.cost[chosen]-actual.cost[best];dst[6]=m.base;dst[7]=incumbent;
    dst[8]=chosen;dst[9]=best;dst[10]=margin;
    dst[11]=m.data[chosen][0]-m.data[best][0];
    dst[12]=m.data[m.base][0]-actual.cost[m.base];
}
extern "C" int common33(int count,double th,double cut,const double* inc,const double* net,
    const double* state,const double* par,const double* weights,const double* ref,
    const double* plant,const double* truep,const double* mech,const double* load,
    const double* s2,const double* p2,const double* w2,const int* sources,
    const unsigned char* actions,double* diag,double* score){
    Scratch z;
    for(int i=0;i<count;i++){
        SimState ss[3]{};Past past[3];Arrival33 trace[3];bool switched[3]{};
        Input in[3]{{par+i*K*16,ref+i*N},{p2+i*K*16,ref+i*N},{p2+i*K*16,ref+i*N}};
        Oracle real{truep+i*16,mech+i*4,load+i*N};Perf cost;
        for(int k=0;k<3;k++){
            start(ss[k],i,k?s2:state,k?w2:weights,plant);
            trace[k].saved=ss[k].obs.states;past[k].command=in[k].ref[0];
        }
        for(int j=0;j<COUNT;j++){
            int t=j*H,u=i*COUNT+j,n=std::min(M,N-t),src=sources[u],issued_id=actions[u];
            Counter33 reality;reality.score(ss[0],in[0],real,t,n);
            for(int k=0;k<3;k++){
                auto& s=ss[k];auto& h=trace[k];auto& p=past[k];
                if(k&&src>=0)std::copy_n(ss[0].obs.sensed[src],2,s.obs.sensed[src]);
                if(!ingest33(s,p,in[k],h,src,t,k==2?2:0))return -1;
                auto m=forecast(z,in[k],s.obs,j,s.last);
                int a=policy(m,j,inc,th,7),pick=a;
                if(!switched[k]&&t+3*H<=N){
                    double feat[A*D32];features32(m,p,in[k],t,feat);
                    auto d=value32(feat,a,net);
                    if(d.value<cut){pick=d.id;switched[k]=true;}
                }
                if(!k&&pick!=issued_id)return -2;
                assess33(reality,s.obs,m,z,n,a,pick,diag+(u*3+k)*E33);
                double command=in[k].ref[t]+off[issued_id];
                std::fill_n(h.command+t,H,command);
                if(k){predict_step(s.obs,in[k],t,H,issued_id);s.last=issued_id;p.command=command;}
            }
            issued(ss[0],past[0],in[0],real,j,issued_id,cost);
        }
        cost.save(score+6*i);
    }
    return 0;
}
}
