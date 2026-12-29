// Synthetic local mechanics and exact-in-time servo queue. Only for development.
// Coordinates a, va, q, w, i, command shaper, friction memory, each of width six.
// All evolving states use SI. The integrator and the multi-direction tangent share code.
#include <cmath>
#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>

namespace {
using std::abs;
constexpr int R=6,H=42,F=48,B=28,CC=6+2*B*F,NS=80;
using V=double[6];
using A=double[6][6];
inline double product(const double* a,const double* b){
    return (a[0]*b[0]+a[1]*b[1])+(a[2]*b[2]+a[3]*b[3])+(a[4]*b[4]+a[5]*b[5]);
}
inline void setzero(double* a,int n){std::fill(a,a+n,0.);}
inline double sign(double v){return double(v>0.)-double(v<0.);}
bool inverse(const A& M,A& V0){
    A L={};V d={};
    for(int i=0;i<6;++i){
        for(int j=0;j<=i;++j){
            double v=M[i][j];
            for(int k=0;k<j;++k)v-=L[i][k]*L[j][k];
            if(i==j){if(v<=1.e-9)return false;L[i][i]=std::sqrt(v);d[i]=1./L[i][i];}
            else L[i][j]=v*d[j];
        }
    }
    A W={};
    for(int j=0;j<6;++j){
        W[j][j]=d[j];
        for(int i=j+1;i<6;++i){
            double y=0.;for(int k=j;k<i;++k)y-=L[i][k]*W[k][j];W[i][j]=d[i]*y;
        }
    }
    for(int i=0;i<6;++i)for(int j=0;j<=i;++j){
        double y=0.;for(int k=i;k<6;++k)y+=W[k][i]*W[k][j];V0[i][j]=V0[j][i]=y;
    }
    return true;
}

struct Rigid{
    // xdd = Minv * [tau + b + Aq (q-qc) + Aw (w-wc)]
    A inv,Aq,Aw;
    V b,qc,wc,dm;
    double tip[3],J[6][6],center[3];
    bool reset(const double* c,const double* x,double mass,const double* tau,const double* passive){
        const double* p=c+6;
        const double* r=p+B*F;
        alignas(64) double val[F],slope[6][F],unit[F],unitg[6][F];
        std::copy(x+12,x+18,qc);std::copy(x+18,x+24,wc);
        V d;
        for(int j=0;j<6;++j)d[j]=qc[j]-c[j];
        // 1, d_i, d_i*d_j / (1+(i==j)), with symmetric second derivatives.
        for(int k=0;k<F;++k){val[k]=p[k]+mass*r[k];unit[k]=r[k];}
        for(int j=0;j<6;++j){
            for(int k=0;k<F;++k){
                const int pos=(1+j)*F+k;
                double v=p[pos]+mass*r[pos];
                val[k]+=d[j]*v;unit[k]+=d[j]*r[pos];slope[j][k]=v;unitg[j][k]=r[pos];
            }
        }
        int m=7;
        for(int j=0;j<6;++j)for(int l=j;l<6;++l,++m){
            const double f=d[j]*d[l]*(j==l?.5:1.);
            for(int k=0;k<F;++k){
                const int pos=m*F+k;
                double v=p[pos]+mass*r[pos];
                val[k]+=f*v;unit[k]+=f*r[pos];
                slope[j][k]+=d[l]*v;unitg[j][k]+=d[l]*r[pos];
                if(l!=j){slope[l][k]+=d[j]*v;unitg[l][k]+=d[j]*r[pos];}
            }
        }
        A M;
        for(int i=0;i<6;++i){
            for(int j=0;j<6;++j){M[i][j]=val[i*6+j];J[i][j]=slope[j][42+i];}
            if(i<3){tip[i]=val[42+i];center[i]=val[45+i];}
        }
        if(!inverse(M,inv))return false;
        V rhs,acc;
        for(int i=0;i<6;++i){
            double h=val[36+i]+passive[i]*wc[i];
            double hm=unit[36+i];
            for(int j=0;j<6;++j){
                double cv=0.,cm=0.;
                for(int k=0;k<6;++k){
                    cv+=(slope[k][i*6+j]+slope[j][i*6+k]-slope[i][j*6+k])*wc[k];
                    cm+=(unitg[k][i*6+j]+unitg[j][i*6+k]-unitg[i][j*6+k])*wc[k];
                }
                h+=.5*wc[j]*cv;hm+=.5*wc[j]*cm;
                Aw[i][j]=-cv-(i==j?passive[i]:0.);
            }
            b[i]=-h;dm[i]=-hm;rhs[i]=tau[i]-h;
        }
        for(int i=0;i<6;++i)acc[i]=product(inv[i],rhs);
        for(int i=0;i<6;++i){
            dm[i]-=product(unit+i*6,acc);
            for(int j=0;j<6;++j)Aq[i][j]=-slope[j][36+i]-product(slope[j]+6*i,acc);
        }
        return true;
    }
    void step(const double* torque,const double* x,double* out) const{
        V a,dq,dw;
        for(int i=0;i<6;++i){dq[i]=x[12+i]-qc[i];dw[i]=x[18+i]-wc[i];}
        for(int i=0;i<6;++i)a[i]=torque[i]+b[i]+product(Aq[i],dq)+product(Aw[i],dw);
        for(int i=0;i<6;++i)out[i]=product(inv[i],a);
    }
};

struct Motor{
    V inertia,k,d,ba,kt,kp,kd,rate,beta,cap,hz,drag,length,delay,damping;
    V origin,rot,g;
    double mass;
};
static_assert(sizeof(Motor)==109*sizeof(double));
struct Tape{
    double torque[6],req[6],drv[6],dotb[6],loss[6];
    int sat[6];
};

inline void shaft(const Motor& p,const double* x,double* tau){
    for(int i=0;i<6;++i)tau[i]=p.k[i]*(x[i]-x[12+i])+p.d[i]*(x[6+i]-x[18+i]);
}
inline void rhs(const Motor& p,const Rigid& r,const double* x,const double* u,double* dx,Tape& a){
    shaft(p,x,a.torque);
    for(int i=0;i<6;++i){
        double v=x[i+6],w=x[i+18],z=x[i+30],b=x[i+36];
        double cmd=p.hz[i]>0.?z:u[i];
        double drive=p.rot[i]+cmd-p.origin[i]-x[i];
        double req=p.g[i]+p.kp[i]*drive-p.kd[i]*v;
        a.req[i]=req;a.drv[i]=drive;
        a.sat[i]=int(abs(req)>p.cap[i]);
        const double mem=p.length[i]>0.?(v-abs(v)*b)/p.length[i]:0.;
        const double loss=p.drag[i]*b;
        a.dotb[i]=mem;a.loss[i]=loss;
        dx[i]=v;
        dx[6+i]=(p.kt[i]*x[24+i]-p.ba[i]*v-a.torque[i]-loss)/p.inertia[i];
        dx[12+i]=w;
        dx[24+i]=p.rate[i]*(std::clamp(req,-p.cap[i],p.cap[i])/p.kt[i]-x[24+i])-p.beta[i]*v;
        dx[30+i]=p.hz[i]*(u[i]-z);
        dx[36+i]=mem;
    }
    r.step(a.torque,x,dx+18);
}
struct Stats{
    double w[25],peak[12];
    int sample[12];
    int count;
    void reset(){setzero(w,25);setzero(peak,12);std::fill(sample,sample+12,-1);count=0;}
    void update(const double* x,const Tape& a,int t,double* row){
        for(int i=0;i<12;++i){
            double val=i<6?x[24+i]:a.torque[i-6];
            if(abs(val)>peak[i]){peak[i]=abs(val);sample[i]=t;}
            if(row)row[48+i]=std::max(row[48+i],abs(val));
        }
    }
    void moment(const double* x,const Tape& a,const double* de){
        ++count;for(int i=0;i<3;++i)w[0]+=de[i]*de[i];
        for(int i=0;i<6;++i){
            w[1+i]+=x[24+i]*x[24+i];w[7+i]+=a.torque[i]*a.torque[i];
        }
    }
    void dump(double* y)const{
        for(int i=0;i<13;++i)y[i]=std::sqrt(w[i]/count)*(i==0?1000.:1.);
        for(int i=0;i<12;++i)y[13+i]=peak[i];
    }
};

// Dense directional derivatives in a vectorizable dimension. ID has 49 active columns.
// Control has 8 x 6 input perturbations. Parameter columns use physical units except
// delay, which is differentiated at a declared interpolation interval (in ms).
template<int K> struct alignas(64) Grad{
    using Row=double[K];
    Row x[H],mid[H],dx[H],tm[6],u[6],past[6],eff[6],sum[13],peak[12];
    void init(){std::memset(this,0,sizeof(*this));}
    void issue(const double* control,const double* old,const double* feedback,
               const double* slew,const int* sat,int tick,int start,const Motor& p){
        for(int j=0;j<6;++j){
            std::copy(u[j],u[j]+K,past[j]);
            if(sat[j]==1||sat[j]==-1)continue; // slew tied to last command
            if(sat[j]==2||sat[j]==-2||tick<start){setzero(u[j],K);continue;}
            for(int l=0;l<K;++l)u[j][l]=-feedback[0]*x[12+j][l];
            if constexpr(K==48){if(tick-start<8)u[j][(tick-start)*6+j]+=1.;}
        }
        (void)control;(void)old;(void)slew;(void)p;
    }
    void command(const Motor& p,const double* old,const double* u0,int tick){
        for(int j=0;j<6;++j){
            double w=std::clamp(1.+tick-p.delay[j],0.,1.);
            for(int l=0;l<K;++l)eff[j][l]=past[j][l]+w*(u[j][l]-past[j][l]);
            if constexpr(K==56){
                const int mark=int(std::floor(p.delay[j]-(p.delay[j]>=8.?1.e-8:0.)));
                if(tick==mark)eff[j][25+j]+=old[j]-u0[j];
            }
        }
    }
    void apply(const Motor& p,const Rigid& r,const double* state,const double* u0,
               const Tape& a,const Row* v){
        alignas(64) Row rhsq[6];
        for(int j=0;j<6;++j){
            const double k=p.k[j],d=p.d[j],w=state[j+6],b=state[j+36];
            const double c=p.hz[j],c1=c>0.?1.:0.;
            const double il=p.length[j]>0.?1./p.length[j]:0.;
            const double s=double(!a.sat[j])/p.kt[j];
            const double rot=1./p.inertia[j];
            const double vf=(1.-sign(w)*b)*il,bf=-abs(w)*il;
            const double in=1.-c1;
            for(int l=0;l<K;++l){
                const double va=v[j+6][l];
                const double dt=k*(v[j][l]-v[j+12][l])+d*(va-v[j+18][l]);
                tm[j][l]=dt;
                const double command=c1*v[j+30][l]+in*eff[j][l];
                const double dreq=p.kp[j]*(command-v[j][l])-p.kd[j]*va;
                dx[j][l]=va;
                dx[j+6][l]=(p.kt[j]*v[j+24][l]-p.ba[j]*va-dt-p.drag[j]*v[j+36][l])*rot;
                dx[j+12][l]=v[j+18][l];
                dx[j+24][l]=p.rate[j]*(s*dreq-v[j+24][l])-p.beta[j]*va;
                dx[j+30][l]=c*(eff[j][l]-v[j+30][l]);
                dx[j+36][l]=va*vf+v[j+36][l]*bf;
            }
            if constexpr(K==56){
                double direct=w-state[j+18];
                tm[j][7+j]+=direct;
                dx[j+6][7+j]-=direct*rot;
                dx[j+6][37+j]-=b*rot;
                dx[j+24][1+j]+=p.rate[j]*s*a.drv[j];
                dx[j+24][13+j]-=p.rate[j]*s*w;
                dx[j+24][19+j]+=std::clamp(a.req[j],-p.cap[j],p.cap[j])/p.kt[j]-state[j+24];
                if(c>0.)dx[j+30][31+j]+=u0[j]-state[j+30];
                dx[j+36][43+j]-=il*a.dotb[j];
            }
        }
        for(int i=0;i<6;++i){
            for(int l=0;l<K;++l){
                double u=tm[i][l];
                for(int j=0;j<6;++j)u+=r.Aq[i][j]*v[j+12][l]+r.Aw[i][j]*v[j+18][l];
                rhsq[i][l]=u;
            }
            if constexpr(K==56)rhsq[i][0]+=r.dm[i];
        }
        for(int i=0;i<6;++i){
            for(int l=0;l<K;++l){
                double v0=r.inv[i][0]*rhsq[0][l];
                for(int j=1;j<6;++j)v0+=r.inv[i][j]*rhsq[j][l];
                dx[18+i][l]=v0;
            }
        }
    }
    void store(const Rigid& r,const double* state,const double* err,const Tape& a,const Stats& s,int t,
               const Row* v,bool frame){
        for(int j=0;j<6;++j){
            if(s.sample[j]==t){
                double w=sign(state[24+j]);for(int l=0;l<K;++l)peak[j][l]=w*v[24+j][l];
            }
            if(s.sample[6+j]==t){
                double w=sign(a.torque[j]);for(int l=0;l<K;++l)peak[6+j][l]=w*tm[j][l];
            }
            if(frame){
                double t0=err[0]*r.J[0][j]+err[1]*r.J[1][j]+err[2]*r.J[2][j];
                for(int l=0;l<K;++l){
                    sum[0][l]+=t0*v[12+j][l];
                    sum[j+1][l]+=state[24+j]*v[24+j][l];
                    sum[j+7][l]+=a.torque[j]*tm[j][l];
                }
            }
        }
    }
    void dump(double* out,const double* ys,const Stats& s){
        for(int j=0;j<13;++j){
            double scale=(j?1.:1.e6)/(s.count*std::max(1.e-12,ys[j]));
            for(int l=0;l<K;++l)*out++=sum[j][l]*scale;
        }
        std::memcpy(out,peak,sizeof(peak));
    }
};
template<int K> int run(const Motor& p,const double* coeff,const double* plan,int ticks,int start,int sub,int refresh,
    double* state,double* prev,const double* target,double* trace,double* obs,double* cost,double* sensitivity,
    double* history,double* command){
    // plan[t] has 6 bias, 6 reference and 1 feedback gain. All signals are pre-issue.
    // State and prev are caller-owned arrays; the trace includes left-endpoint quantities.
    Grad<(K==0?8:K)> v;
    if constexpr(K)v.init();
    Rigid r{};
    Stats s;s.reset();
    int horizon=0,index=0;
    const double dt=.001/sub;
    for(int n=0;n<ticks;++n){
        const double* input=plan+13*n;
        const double* c=coeff+n*CC;
        V u;int flags[6];
        for(int j=0;j<6;++j){
            double a=input[j]+input[12]*(input[6+j]-state[j+12]);
            double w=std::clamp(a,prev[j]-.025,prev[j]+.025);
            int k=(a>w)-(a<w);
            u[j]=std::clamp(w,p.origin[j]-.12,p.origin[j]+.12);
            if(w!=u[j])k=2*((w>u[j])-(w<u[j]));
            flags[j]=k;
            if(command)command[6*n+j]=u[j];
        }
        if constexpr(K)v.issue(u,prev,input+12,nullptr,flags,n,start,p);
        for(int m=0;m<50;++m){
            const int ms=50*n+m;
            V effort,ue;
            for(int j=0;j<6;++j)ue[j]=prev[j]+(u[j]-prev[j])*std::clamp(1.+m-p.delay[j],0.,1.);
            if constexpr(K)v.command(p,prev,u,m);
            if(m%refresh==0){
                shaft(p,state,effort);
                if(!r.reset(c,state,p.mass,effort,p.damping))return 3;
            }
            double* row=trace?trace+ms*NS:nullptr;
            if(row){setzero(row,NS);std::copy(state,state+H,row);}
            double err[3]={};
            if(n>=start || row){
                V dq;
                for(int j=0;j<6;++j)dq[j]=state[j+12]-r.qc[j];
                for(int j=0;j<3;++j){
                    double pos=r.tip[j]+product(r.J[j],dq);
                    err[j]=pos-(target&&n>=start?target[(ms-50*start)*3+j]:0.);
                    if(row)row[60+j]=pos;
                }
            }
            for(int b=0;b<sub;++b){
                double half[H],dx[H];
                for(int mid=0;mid<=1;++mid,++index){
                    Tape a;
                    const double* z=mid?half:state;
                    rhs(p,r,z,ue,dx,a);
                    if(row){
                        if(!mid&&!b){
                            std::copy(a.torque,a.torque+6,row+42);
                            std::copy(dx+18,dx+24,row+64);
                            for(int j=0;j<3;++j)row[70+j]=r.center[j]+product(r.J[j+3],state+12)-product(r.J[j+3],r.qc);
                        }
                        for(int j=0;j<6;++j)if(a.sat[j])row[63]=1.;
                    }
                    if(n>=start){
                        s.update(z,a,index,row);
                        if(!mid&&!b)s.moment(z,a,err);
                    }else if(row){
                        for(int j=0;j<6;++j){
                            row[48+j]=std::max(row[48+j],abs(z[24+j]));
                            row[54+j]=std::max(row[54+j],abs(a.torque[j]));
                        }
                    }
                    if constexpr(K){
                        const auto* vx=mid?v.mid:v.x;
                        v.apply(p,r,z,ue,a,vx);
                        if constexpr(K==48)if(n>=start)v.store(r,z,err,a,s,index,vx,!mid&&!b);
                        auto* to=mid?v.x:v.mid;
                        const double h=mid?dt:dt*.5;
                        for(int j=0;j<H;++j)for(int l=0;l<K;++l)to[j][l]=v.x[j][l]+h*v.dx[j][l];
                    }
                    double* dest=mid?state:half;
                    double h=mid?dt:.5*dt;
                    for(int j=0;j<H;++j)dest[j]=state[j]+h*dx[j];
                }
            }
        }
        std::copy(u,u+6,prev);
        if(obs){
            for(int j=0;j<12;++j){
                int k=j+(j<6?12:18);
                obs[n*12+j]=state[k];
                if constexpr(K==56)std::copy(v.x[k],v.x[k]+49,history+49*(n*12+j));
            }
        }
        for(int j=0;j<H;++j)if(!std::isfinite(state[j])||abs(state[j])>1.e4)return 4;
        if(n>=start && cost && (n-start+1==4||n-start+1==11||n==ticks-1)){
            double* output=cost+horizon*25;
            s.dump(output);
            if constexpr(K==48)v.dump(sensitivity+horizon*25*K,output,s);
            ++horizon;
        }
    }
    return 0;
}
}
extern "C" int response(int job,const double* par,const double* coeff,const double* plan,int ticks,int start,int sub,
    int refresh,double* state,double* prev,const double* target,double* trace,double* obs,double* cost,
    double* sensitivity,double* history,double* command){
    if(!par||!coeff||!plan||!state||!prev||ticks<=0||start<0||start>ticks||sub<1||refresh<1)return 1;
    Motor p;std::memcpy(&p,par,sizeof(p));
    #define USE(N) return run<N>(p,coeff,plan,ticks,start,sub,refresh,state,prev,target,trace,obs,cost,sensitivity,history,command)
    if(job==48 && sensitivity && cost){USE(48);}
    if(job==56 && history && obs){USE(56);}
    if(!job){USE(0);}
    return 2;
}
