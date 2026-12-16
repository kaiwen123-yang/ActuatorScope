// AS-P13C single-direction approximation. Build in a different library.
// A and the last-available residual solve are exact. Approximate only B.
#include "p13_core.cpp"

extern "C" int p13_direction(void* handle,const int* actual,double* directions) {
    auto& q=*static_cast<p13::Planner*>(handle);
    if(q.nv!=5 || q.time<0) return 0;
    P p0[4]; X x0[4];
    const int stop=q.time==0?q.cut:240+q.time-17;
    for(int m=0;m<q.nm;m++){
        double a[4][4]{}, g[4]{};
        for(int t=stop-120;t<stop;t++) {
            int s=q.source(t);
            if(s<0) continue;
            for(int c=0;c<2;c++){
                const double pred=q.history[0][m][s][c];
                const double residual=clip((pred-q.rx[t][c?5:1])/p13::sigma[c],6.);
                double z[4];
                for(int k=0;k<4;k++) {
                    z[k]=.1*(q.history[k+1][m][s][c]-pred)/(.002*p13::sigma[c]);
                    g[k]+=z[k]*residual;
                    for(int j=0;j<=k;j++) a[k][j]+=z[k]*z[j];
                }
            }
        }
        for(int k=0;k<4;k++) a[k][k]+=1.;
        if(!p13::solve(a,g)) return 0;
        double norm=0.;
        for(double v:g) norm+=v*v;
        norm=std::sqrt(norm);
        p0[m]=q.theta[1][m];
        x0[m]=q.state[1][m];
        q.theta[1][m]=q.theta[0][m];
        for(int k=0;k<4;k++) {
            double u=norm<1.e-12?0.:g[k]/norm;
            directions[m*4+k]=u;
            q.theta[1][m][p13::coord[k]]+=.002*p13::unit[k]*u;
        }
    }
    // Rebuild the directional state using the SAME commands that this
    // policy actually committed. Never reuse its unexecuted tail.
#pragma omp parallel for schedule(static) num_threads(4)
    for(int m=0;m<q.nm;m++){
        X init=Model::start(q.prefix[0]), temp;
        double y[240], k=0.;
        const auto& p=q.theta[1][m];
        rollout(1,240,1,1,init.data(),p.data(),q.prefix,&k,nullptr,temp.data(),y);
        for(int t=0;t<q.time;t+=17) {
            int j=actual[t/17];
            init=temp;
            rollout(1,17,1,1,init.data(),p.data(),q.old.plan[j].data()+t,&q.old.gains[j],
                    nullptr,temp.data(),y);
        }
        q.state[1][m]=temp;
    }
    q.branches(1,2,false);
    for(int m=0;m<q.nm;m++) {
        q.theta[1][m]=p0[m];
        q.state[1][m]=x0[m];
        for(int j=0;j<49;j++) for(int t=0;t<20;t++) {
            double directional=q.bb[m][j][t][0];
            for(int k=0;k<4;k++) q.bb[m][j][t][k]=directional*directions[m*4+k];
        }
    }
    return 1;
}
