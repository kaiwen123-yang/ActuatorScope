// AS-P13C. CPU double precision. No bus access, no ground-truth state.
// Reuse the same discrete equations and coarse initialization as AS-P12C.
#include "p12_core.cpp"
#include <limits>

namespace p13 {
constexpr int M=4, A=4, T=200, J=7, NT=20, N=440, F=10, PAST=120;
constexpr int axes[F]={0,1,2,3,4,5,6,10,13,15};
constexpr double scale[F]={5.,.16,25.,.65,.0016,75.,.0006,.20,.18,.25};
constexpr double lo[F]={16.8,.39,51.,1.701,.0033,110.,0.,.16,-.30,.60};
constexpr double hi[F]={39.2,.91,119.,3.969,.0087,320.,.0018,1.,.30,1.4};
constexpr int coord[A]={0,3,4,15};
constexpr double unit[A]={28.,2.835,.006,1.};
constexpr double sigma[2]={.0006,.08};
constexpr int workers=4;
using Row=std::array<double,8>;
using Response=std::array<double,200>;
using S=std::array<double,2>;
using Sensor=std::array<S,N>;
using Error=std::array<double,480>;

template<int d>
bool solve(double (&a)[d][d],double (&g)[d]) {
    // Cholesky of a small symmetric positive definite normal matrix.
    for(int i=0;i<d;i++){
        for(int j=0;j<=i;j++){
            double z=a[i][j];
            for(int k=0;k<j;k++) z-=a[i][k]*a[j][k];
            if(i==j && (!(z>0.) || !std::isfinite(z))) return false;
            a[i][j]=i==j?std::sqrt(z):z/a[j][j];
        }
        for(int j=0;j<i;j++) g[i]-=a[i][j]*g[j];
        g[i]/=a[i][i];
    }
    for(int i=d-1;i>=0;i--){
        for(int j=i+1;j<d;j++) g[i]-=a[j][i]*g[j];
        g[i]/=a[i][i];
    }
    return true;
}

struct Planner {
    Model old;
    int cut,nm,nv,time=-1;
    int owner[J],tail[J],leader[J],rest[J],nfirst,nlast;
    bool gn,seven;
    Row rx[N]{};
    double committed[64]{};
    P theta[5][M]{};
    X state[5][M]{};
    Sensor history[5][M]{};
    double prior[M]{},recent[M]{},weight[M]{};
    double innov[M][PAST][2]{}, aa[M][PAST][2][A]{};
    double bb[M][49][NT][A]{},events[M][49][NT][8]{};
    double delta[M][49][NT]{},base[M][49][T]{};
    double squared[M][49]{},linear[M][49][NT]{};
    double raw[M][49]{},cost[M][49]{};
    double prefix[240]{};
    double fallback_score[J]{};
    int backup=-1;
    explicit Planner(const double* bank, const double* plans,const double* gain,
                     const double* r, const double* visible, const double* seq,
                     int length, int modes, int signed_head, int continuous, int menu7)
        :old(bank,plans,gain,r),cut(length),nm(modes),nv(signed_head?5:1),
         gn(continuous),seven(menu7) {
        std::memcpy(rx,visible,cut*sizeof(Row));
        std::copy(seq,seq+240-cut,committed);
        for(int t=0;t<cut;t++) prefix[t]=rx[t][0];
    }
    int source(int t) const {
        if(rx[t][4]!=0. || !(rx[t][3]>=0.) || !std::isfinite(rx[t][3])) return -1;
        int s=t-int(std::nearbyint(1000.*rx[t][3]));
        return s>=0 && s<=t ? s : -1;
    }
    double residual(const P& p, Error& r) const {
        X z0=Model::start(prefix[0]), z;
        double tr[240*9], q[240],k=0.,loss=0.;
        rollout(1,cut,1,1,z0.data(),p.data(),prefix,&k,tr,z.data(),q);
        for(int t=0;t<cut;t++) {
            int s=source(t);
            for(int c=0;c<2;c++) {
                double e=s<0?0.:(tr[9*s+c]-rx[t][c?5:1])/sigma[c];
                r[t*2+c]=e;
                loss+=9.*robust(e);
            }
        }
        return loss;
    }
    void improve() {
        P init[M];
        Error r[M],d[M][F];
        double damping[M]={1.5,1.5,1.5,1.5}, obj[M]{};
        for(int m=0;m<nm;m++){
            for(int i=0;i<F;i++) {
                double &a=theta[0][m][axes[i]];
                a=std::clamp(a,lo[i],hi[i]);
            }
            init[m]=theta[0][m];
            obj[m]=residual(init[m],r[m]);
        }
        for(int step=0;step<6;step++) {
#pragma omp parallel for schedule(static) num_threads(workers)
            for(int j=0;j<nm*F;j++) {
                int m=j/F, i=j%F;
                P alt=theta[0][m];
                double eps=alt[axes[i]]+.002*scale[i]>hi[i]?-.002:.002;
                alt[axes[i]]+=eps*scale[i];
                residual(alt,d[m][i]);
                for(int k=0;k<2*cut;k++) d[m][i][k]=(d[m][i][k]-r[m][k])/eps;
            }
#pragma omp parallel for schedule(static) num_threads(workers)
            for(int m=0;m<nm;m++) {
                double h[F][F]{},b[F]{};
                for(int k=0;k<2*cut;k++) {
                    double w=1./std::sqrt(1.+r[m][k]*r[m][k]/9.);
                    for(int i=0;i<F;i++) {
                        double a=w*d[m][i][k];
                        b[i]-=a*r[m][k];
                        for(int j=0;j<=i;j++) h[i][j]+=a*d[m][j][k];
                    }
                }
                for(int i=0;i<F;i++) {
                    h[i][i]+=1.+damping[m]*(1.+.02*h[i][i]);
                    b[i]-=(theta[0][m][axes[i]]-init[m][axes[i]])/scale[i];
                }
                if(!solve(h,b)) { damping[m]=100.; continue; }
                P proposal=theta[0][m];
                double reg=0.;
                for(int i=0;i<F;i++) {
                    int c=axes[i];
                    proposal[c]=std::clamp(proposal[c]+scale[i]*std::tanh(b[i]),lo[i],hi[i]);
                    double v=(proposal[c]-init[m][c])/scale[i];
                    reg+=.5*v*v;
                }
                Error candidate{};
                double loss=residual(proposal,candidate)+reg;
                if(loss<obj[m]) {
                    theta[0][m]=proposal;
                    r[m]=candidate;
                    obj[m]=loss;
                    damping[m]=std::max(.01,damping[m]*.35);
                } else damping[m]=std::min(100.,damping[m]*4.);
            }
        }
    }
    double request(int j,int t) const {
        return t<T ? old.plan[j][t] : old.ref[T-1];
    }
    double ref(int t) const { return old.ref[std::min(t,T-1)]; }
    void group(int t) {
        auto create=[&](int begin,int end,int* keys,int* ids){
            int n=0;
            for(int j=0;j<J;j++){
                int k=0;
                for(;k<n;k++){
                    int other=ids[k];
                    if(old.gains[j]!=old.gains[other]) continue;
                    int i=begin;
                    while(i<end && request(j,t+i)==request(other,t+i)) i++;
                    if(i==end) break;
                }
                keys[j]=k;
                if(k==n) ids[n++]=j;
            }
            return n;
        };
        nfirst=create(0,17,owner,leader);
        nlast=create(17,200,tail,rest);
    }
    int reserve(int t,int last) {
        // Always prepare a time-tagged, independently valid seven-way G0.
        if(t==0){
            double masked[223*8]{};
            std::memcpy(masked,rx,cut*sizeof(Row));
            for(int i=cut;i<223;i++) {
                masked[8*i]=prefix[cut-1];
                masked[8*i+4]=1.;
            }
            old.identify(masked);
            for(int i=0;i<M;i++) theta[0][i]=old.p[i];
            X s=Model::start(prefix[0]);
            double k=0.,q[240];
            std::copy(committed, committed+240-cut,prefix+cut);
            rollout(1,240,1,1,s.data(),old.p[0].data(),prefix,&k,nullptr,old.x[0].data(),q);
        } else {
            X z{};
            double q[17];
            rollout(1,17,1,1,old.x[0].data(),old.p[0].data(),old.plan[last].data()+t-17,
                    &old.gains[last],nullptr,z.data(),q);
            old.x[0]=z;
        }
        double u[J][T],y[J][T];
        X z[J];
        for(int j=0;j<J;j++) for(int a=0;a<T;a++) u[j][a]=request(j,t+a);
        rollout(1,T,J,workers,old.x[0].data(),old.p[0].data(),u[0],old.gains,nullptr,z[0].data(),y[0]);
        backup=0;
        for(int j=0;j<J;j++) {
            double score=0.;
            for(int a=0;a<T;a++) { double e=y[j][a]-ref(t+a);score+=e*e; }
            fallback_score[j]=score;
            if(score<fallback_score[backup]) backup=j;
        }
        return backup;
    }
    void advance(int t,int last) {
        time=t;
        if(!t) {
            if(gn) improve();
            for(int a=1;a<nv;a++) for(int m=0;m<nm;m++) {
                theta[a][m]=theta[0][m];
                theta[a][m][coord[a-1]]+=.002*unit[a-1];
            }
        }
        int start=t==0?0:240+t-17, len=t==0?240:17;
        const double* u=t==0?prefix:old.plan[last].data()+t-17;
        double gain=t==0?0.:old.gains[last];
#pragma omp parallel for schedule(static) num_threads(workers)
        for(int j=0;j<nm*nv;j++) {
            int m=j%nm, a=j/nm;
            X z=t==0?Model::start(prefix[0]):state[a][m];
            double tr[240*9],q[240];
            rollout(1,len,1,1,z.data(),theta[a][m].data(),u,&gain,tr,state[a][m].data(),q);
            for(int k=0;k<len;k++) history[a][m][start+k]={tr[k*9],tr[k*9+1]};
        }
        if(t==0) for(int m=0;m<nm;m++) {
            double e=0.;
            for(int k=0;k<cut;k++){
                int s=source(k);
                if(s>=0) for(int c=0;c<2;c++)
                    e+=robust((history[0][m][s][c]-rx[k][c?5:1])/sigma[c]);
            }
            prior[m]=e/(2.*cut);
        }
        group(t);
    }
    // Full propagation from each estimated state. The exact shared first
    // segment and unique tail combinations are expanded in original order.
    void branches(int begin,int end,bool export_features) {
        int rows=nm*(end-begin);
        const int nc=nfirst*nlast;
        int combinations=seven?J:nc;
        int horizon=seven?T:183;
        std::vector<X> x(rows), mid(rows*nfirst), out(rows*combinations);
        std::vector<P> p(rows), repeat(rows*nfirst);
        std::vector<double> ua(rows*nfirst*17),ga(rows*nfirst),ya(ua.size());
        std::vector<double> ub(rows*combinations*horizon),gb(rows*combinations),yb(ub.size());
        std::vector<double> ta(export_features?9*ua.size():0),tb(export_features?9*ub.size():0);
        for(int r=0;r<rows;r++) {
            int a=begin+r/nm,m=r%nm;
            x[r]=state[a][m]; p[r]=theta[a][m];
            for(int j=0;j<nfirst;j++) {
                int l=r*nfirst+j;
                ga[l]=old.gains[leader[j]];
                repeat[l]=p[r];
                for(int k=0;k<17;k++) ua[17*l+k]=request(leader[j],time+k);
            }
            for(int j=0;j<combinations;j++) {
                int l=r*combinations+j;
                int c=seven?j:rest[j%nlast];
                gb[l]=old.gains[c];
                for(int k=0;k<horizon;k++) ub[l*horizon+k]=request(c,time+k+(seven?0:17));
            }
        }
        if(!seven)
            rollout(rows,17,nfirst,workers,x[0].data(),p[0].data(),ua.data(),ga.data(),
                    export_features?ta.data():nullptr,mid[0].data(),ya.data());
        rollout(seven?rows:rows*nfirst,horizon,seven?J:nlast,workers,
                seven?x[0].data():mid[0].data(),seven?p[0].data():repeat[0].data(),
                ub.data(),gb.data(),export_features?tb.data():nullptr,out[0].data(),yb.data());
        for(int r=0;r<rows;r++) {
            int a=begin+r/nm,m=r%nm;
            for(int j=0;j<49;j++) {
                int first=j/J, second=seven?first:j%J;
                int left=(r*nfirst+owner[first])*17;
                int right=(r*combinations+(seven?first:owner[first]*nlast+tail[second]))*horizon;
                if(!a) {
                    squared[m][j]=0.;
                    std::fill(linear[m][j],linear[m][j]+NT,0.);
                }
                for(int k=0;k<T;k+=(a?10:1)){
                    bool early=!seven && k<17;
                    int index=early?left+k:right+k-(seven?0:17);
                    double pred=1000.*(early?ya[index]:yb[index]);
                    if(a) bb[m][j][k/10][a-1]=(pred-base[m][j][k])/.002;
                    else {
                        base[m][j][k]=pred;
                        double e=pred-1000.*ref(time+k);
                        squared[m][j]+=e*e;
                        linear[m][j][k/10]+=2.*e;
                        if(export_features && k%10==0) {
                            const double* v=(early?ta.data():tb.data())+index*9;
                            double ev[8]={v[0]*10,v[1]/4,v[5]/8,(v[4]-std::abs(v[3]))/3,
                                          v[6],(v[0]-v[2])*100,v[7]*5,v[8]/8};
                            std::copy(ev,ev+8,events[m][j][k/10]);
                        }
                    }
                }
            }
        }
    }
    int select(int variant) const {
        double best=1.e100;
        int pick=-1;
        for(int j=0;j<49;j++) {
            if((seven || variant==0) && j%J!=j/J) continue;
            double v=0.;
            for(int m=0;m<nm;m++) v+=weight[m]*(variant==2?cost[m][j]:raw[m][j]);
            if(v<best) {best=v;pick=j;}
        }
        return pick;
    }
    int preview() const {
        // Uses scores accumulated only through the preceding decision.
        // It can be queued before receiving the latest block.
        double best=1.e100;
        int pick=-1;
        for(int j=0;j<49;j++) {
            if(seven && j%J!=j/J) continue;
            double v=0.;
            for(int m=0;m<nm;m++) v+=std::sqrt(squared[m][j]/T)/
                                   ((1.+10.*prior[m])*(1.+10.*recent[m]));
            if(v<best) {best=v;pick=j;}
        }
        return pick;
    }
    bool update(const double* packets,int* decisions) {
        const int cursor=240+time;
        const int prev=time==0?cut:cursor-17;
        std::memcpy(rx+prev,packets,(cursor-prev)*sizeof(Row));
        double sum=0.;
        for(int m=0;m<nm;m++){
            double g[A]{},h[A][A]{},loss=0.;
            int valid=0;
            for(int r=0;r<PAST;r++) {
                int t=cursor-PAST+r, s=source(t);
                for(int c=0;c<2;c++) {
                    double e=s<0?0.:(history[0][m][s][c]-rx[t][c?5:1])/sigma[c];
                    innov[m][r][c]=e;
                    if(t>=cursor-17 && s>=0) {loss+=robust(e);valid++;}
                    if(nv==1) continue;
                    double z[A];
                    for(int a=0;a<A;a++) {
                        double dx=s<0?0.:(history[a+1][m][s][c]-history[0][m][s][c])/
                                         (.002*sigma[c]);
                        aa[m][r][c][a]=dx;
                        z[a]=.1*dx;
                        g[a]+=z[a]*clip(e,6.);
                        for(int b=0;b<=a;b++) h[a][b]+=z[a]*z[b];
                    }
                }
            }
            if(valid) recent[m]=time==0?loss/valid:.5*(recent[m]+loss/valid);
            weight[m]=1./((1.+10*prior[m])*(1.+10*recent[m]));
            sum+=weight[m];
            for(int a=0;a<A;a++) h[a][a]+=1.;
            if(nv>1 && !solve(h,g)) return false;
            for(int j=0;j<49;j++){
                double value=squared[m][j];
                raw[m][j]=std::sqrt(value/T);
                if(nv>1) for(int k=0;k<NT;k++){
                    double v=0.;
                    for(int a=0;a<A;a++) v-=.1*(bb[m][j][k][a]-bb[m][0][k][a])*g[a];
                    double d=12.*std::tanh(v/12.);
                    delta[m][j][k]=d;
                    value+=d*(linear[m][j][k]+10.*d);
                }
                cost[m][j]=std::sqrt(std::max(0.,value/T));
                if(!std::isfinite(cost[m][j])) return false;
            }
        }
        if(!(sum>0.)) return false;
        for(int m=0;m<nm;m++) weight[m]/=sum;
        for(int j=0;j<3;j++) decisions[j]=select(j);
        return true;
    }
};
} // namespace p13

extern "C" void* p13_create(const double* bank,const double* menu,const double* gains,
        const double* target,const double* h,const double* cmd,int n,int m,int s,int gn,int seven) {
    return new p13::Planner(bank,menu,gains,target,h,cmd,n,m,s,gn,seven);
}
extern "C" void p13_drop(void* ptr) {delete static_cast<p13::Planner*>(ptr);}
extern "C" void* p13_copy(void* ptr) {return new p13::Planner(*static_cast<p13::Planner*>(ptr));}
extern "C" int p13_preview(void* ptr) {return static_cast<p13::Planner*>(ptr)->preview();}
extern "C" int p13_reserve(void* ptr,int t,int last) {
    return static_cast<p13::Planner*>(ptr)->reserve(t,last);
}
extern "C" void p13_plan(void* ptr,int t,int last,int output_events) {
    auto& q=*static_cast<p13::Planner*>(ptr);
    q.advance(t,last);
    q.branches(0,1,output_events!=0);
}
extern "C" void p13_columns(void* ptr) {
    auto& q=*static_cast<p13::Planner*>(ptr);
    q.branches(1,q.nv,false);
}
extern "C" int p13_update(void* ptr,const double* packets,int* out) {
    return static_cast<p13::Planner*>(ptr)->update(packets,out);
}
extern "C" void p13_read(void* ptr,double** z) {
    auto& p=*static_cast<p13::Planner*>(ptr);
#define COPY(i,a) std::memcpy(z[i],p.a,sizeof(p.a))
    COPY(0,theta[0]); COPY(1,state[0]); COPY(2,aa); COPY(3,innov);
    COPY(4,bb); COPY(5,base); COPY(6,prior); COPY(7,weight); COPY(8,delta);
    COPY(9,events); COPY(10,raw); COPY(11,cost);
#undef COPY
    std::memcpy(z[12],p.rx+240+p.time-120,120*sizeof(p13::Row));
}
