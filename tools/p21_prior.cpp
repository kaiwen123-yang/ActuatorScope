// P21: no plant state, labels, layer identity or external load in this ABI.
#include "deploy/p17_drive.cpp"
#include <memory>
extern "C" int p21_prior(int n,const double* bank,const double* rx,
                         double* p,double* x,double* weights,double* delta) {
    const double plan[7*200]{}, gain[7]{}, ref[200]{};
    constexpr int cols[11]={4,15,7,10,11,12,0,1,3,5,6};
    for(int i=0;i<n;i++) {
        const auto* h=rx+i*240*8;
        double committed[40];
        for(int j=0;j<40;j++) committed[j]=h[(j+200)*8];
        auto obj=std::make_unique<p13::Planner>(bank,plan,gain,ref,h,committed,200,4,0,1,0);
        auto& m=*obj;
        drive17::identify(m,h+1600,4);
        m.advance(0,0);
        // The branch cost arrays are still zero. Only the past innovation
        // update is used to form probabilities; real plans enter later.
        int ignored[3];
        if(!m.update(h+1600,ignored)) return -1;
        int best=0;
        for(int a=0;a<4;a++) {
            weights[i*4+a]=m.weight[a];
            if(m.weight[a]>m.weight[best]) best=a;
            std::copy_n(m.theta[0][a].data(),16,p+(i*4+a)*16);
            std::copy_n(m.state[0][a].data(),19,x+(i*4+a)*19);
        }
        auto center=m.theta[0][best];
        p13::Error original{},perturbed{};
        m.residual(center,original);
        for(int a=0;a<11;a++){
            P u=center;
            int j=cols[a];
            if(j==7) u[j]+=(u[j]>=4.?-1.:1.);
            else if(j==10) u[j]+=(u[j]>.96?-.04:.04);
            else if(j==6) u[j]+=.00010;
            else u[j]*=1.05;
            m.residual(u,perturbed);
            for(int t=0;t<480;t++)
                delta[(i*11+a)*480+t]=perturbed[t]-original[t];
        }
    }
    return 0;
}
