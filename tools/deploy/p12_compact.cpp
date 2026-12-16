// Additional exact sharing for P12CE. Preserve the P12C seven-branch fallback.
#define p12_expand p12_dense_expand
#include "p12_core.cpp"
#undef p12_expand

namespace {
thread_local int first_count, second_count, full_count;

double target(const Model& m, int j, int t) {
    int k=m.time+t;
    return k<T?m.plan[j][k]:m.ref[T-1];
}

int group(const Model &m, int begin, int end, int* owner, int* pivot) {
    int n=0;
    for(int j=0;j<J;j++) {
        int k=0;
        for(;k<n;k++) {
            int a=pivot[k];
            if(m.gains[j]!=m.gains[a]) continue;
            int t=begin;
            while(t<end && target(m,j,t)==target(m,a,t)) t++;
            if(t==end) break;
        }
        owner[j]=k;
        if(k==n) pivot[n++]=j;
    }
    return n;
}
} // namespace

extern "C" void p12_expand(void* ptr) {
    Model &m=*static_cast<Model*>(ptr);
    int a[J],b[J],ia[J],ib[J];
    int n=group(m,0,D,a,ia), h=group(m,D,T,b,ib);
    first_count=n; second_count=h;
    Moment table[M][J*J]{};
    bool have[J*J]{};
    // All original seven plans were already evaluated by prepare().
    // Their scores cover any identical two-part plan, whatever its index.
    for(int j=0;j<J;j++) {
        int cell=a[j]*h+b[j];
        have[cell]=true;
        for(int i=0;i<M;i++) table[i][cell]=m.scores[i][j];
    }
    int extra[J*J], missing=0;
    for(int j=0;j<n*h;j++) if(!have[j]) extra[missing++]=j;
    full_count=missing;
    if(missing) {
        double u[M*J*D],k[M*J],q[M*J*D];
        X end[M*J];
        for(int i=0;i<M*n;i++) {
            int j=ia[i%n];
            k[i]=m.gains[j];
            for(int t=0;t<D;t++) u[i*D+t]=target(m,j,t);
        }
        rollout(M,D,n,W,m.x[0].data(),m.p[0].data(),u,k,nullptr,end[0].data(),q);
        constexpr int tail=T-D;
        double later[M*J*J], costs[M*J*J*tail];
        X z[M*J*J],post[M*J*J];
        P params[M*J*J];
        std::vector<double> cmd(M*missing*tail);
        for(int i=0;i<M;i++) for(int l=0;l<missing;l++) {
            int offset=i*missing+l, p=extra[l]/h, j=ib[extra[l]%h];
            z[offset]=end[i*n+p];
            params[offset]=m.p[i];
            later[offset]=m.gains[j];
            for(int t=0;t<tail;t++) cmd[offset*tail+t]=target(m,j,D+t);
        }
        rollout(M*missing,tail,1,W,z[0].data(),params[0].data(),cmd.data(),later,
                nullptr,post[0].data(),costs);
        for(int i=0;i<M;i++) for(int l=0;l<missing;l++) {
            int j=extra[l], p=j/h;
            Moment &s=table[i][j];
            for(int t=0;t<D;t++)
                s.add(1000*(q[(i*n+p)*D+t]-m.ref[std::min(T-1,m.time+t)]),m.kernel[t]);
            for(int t=0;t<tail;t++)
                s.add(1000*(costs[(i*missing+l)*tail+t]-m.ref[std::min(T-1,m.time+D+t)]),
                      m.kernel[D+t]);
        }
    }
    for(int i=0;i<M;i++) for(int j=0;j<J;j++) for(int l=0;l<J;l++)
        m.scores[i][j*J+l]=table[i][a[j]*h+b[l]];
    m.count=J*J;
}

extern "C" void p12_counts(int* out) {
    out[0]=first_count;
    out[1]=second_count;
    out[2]=full_count;
}
