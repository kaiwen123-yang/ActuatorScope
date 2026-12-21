// Same received samples, 51 ms open continuation, no learned head.
#include "p31_core.cpp"
namespace m31 {
extern "C" void short31(int n,const double* state,const double* par,const double* weights,
        const double* reference,const double* plant,const double* truep,const double* mech,const double* load,
        double* results,unsigned char* ids){
    Scratch scratch;
    for(int i=0;i<n;i++){
        SimState s{};start(s,i,state,weights,plant);
        Input in{par+i*K*16,reference+i*N}; Oracle real{truep+16*i,mech+4*i,load+N*i};
        Perf v;
        for(int j=0;j<12;j++){
            if(j)s.obs.correct(j*H-2);
            auto options=forecast(scratch,in,s.obs,j,s.last,3*H);
            int pick=options.base;ids[i*12+j]=pick;
            act(s,in,real,j,pick,v);
        }
        v.save(results+i*6);
    }
}
}
