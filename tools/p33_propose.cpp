// Run the P32 single-deviation rule. Log only information at the first live opportunity.
namespace m31 {
static_assert(H==20 && COUNT==10);
constexpr int V33=68;
static void at_proposal(const double* raw,int base,int pick,const Decision& d,double cut,double* out){
    for(int j=0;j<32;j++){
        double x=std::asinh(raw[pick*32+j]);
        out[j]=x;out[j+32]=x-std::asinh(raw[base*32+j]);
    }
    out[64]=d.value;
    out[65]=cut-d.value;
    out[66]=std::asinh(raw[pick*32]-raw[base*32]);
    out[67]=std::asinh(raw[pick*32+1]-raw[base*32+1]);
}
extern "C" void offer33(int n,double th,double cut,const double* inc,const double* net,
    const double* state,const double* par,const double* weights,const double* ref,
    const double* plant,const double* truep,const double* mech,const double* load,
    const int* source,double* features,double* result,unsigned char* ids,unsigned char* anchor){
    Scratch z;
    for(int i=0;i<n;i++){
        SimState s{};start(s,i,state,weights,plant);
        Input in{par+i*K*16,ref+i*N};Oracle real{truep+16*i,mech+4*i,load+N*i};
        Past p;p.command=in.ref[0];Perf cost;bool changed=false;
        for(int j=0;j<COUNT;j++){
            int u=COUNT*i+j;
            observe(s,p,in,source[u]);
            auto moves=forecast(z,in,s.obs,j,s.last);
            int a=policy(moves,j,inc,th,7);anchor[u]=a;
            if(!changed && j*H+3*H<=N){
                double x[A*D32];features32(moves,p,in,j*H,x);
                auto d=value32(x,a,net);
                if(d.value<cut){
                    at_proposal(x,a,d.id,d,cut,features+i*V33);
                    a=d.id;changed=true;
                }
            }
            ids[u]=a;issued(s,p,in,real,j,a,cost);
        }
        cost.save(result+i*6);
    }
}
}
