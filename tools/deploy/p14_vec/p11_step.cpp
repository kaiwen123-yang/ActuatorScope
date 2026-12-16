// Alternative include path for the P14 host experiment only. The slow path is
// the project's original integrator. Batch eight independent branches per CPU lane group.
#define rollout p14_scalar
#include "../../p11_step.cpp"
#undef rollout
#ifndef __AVX512F__
#error "P14 vector experiment requires AVX-512F. Use the stock build on other hosts."
#endif
namespace vec14 {
using V=double __attribute__((vector_size(64)));
inline V broadcast(double x){return V{}+x;}
inline V mag(V v){return (v<0.)?-v:v;}
inline V bound(V v,V lim){return v>lim?lim:(v< -lim?-lim:v);}
inline void batch(int first,int count,int ticks,int branches,const double *init,const double *params,
                  const double *plan,const double *gain,double *trace,double *end,double *qout) {
    V s[19],p[16],kg,ka;
    int row[8];
    for(int l=0;l<8;l++) {
        row[l]=(first+l)/branches;
        for(int d=0;d<19;d++)s[d][l]=init[row[l]*19+d];
        for(int d=0;d<16;d++)p[d][l]=params[row[l]*16+d];
        kg[l]=gain[first+l];
        ka[l]=1.-std::exp(-6.283185307179586*p[5][l]*.00025);
    }
    auto &a=s[0],&v=s[1],&q=s[2],&w=s[3],&i=s[4],&z=s[5],&pos=s[6],&vel=s[7],
         &heat=s[8],&fr=s[9],&filt=s[10],&last=s[15],&hold=s[16],&older=s[17],&prev=s[18];
    const V zero{},one=broadcast(1.),dt=broadcast(.00025);
    const auto cascade=p[8]==2.,pi=p[8]!=0.,active=kg!=0.;
    for(int t=0;t<ticks;t++){
        V u;
        for(int l=0;l<8;l++)u[l]=plan[(first+l)*ticks+t];
        if(t%17==0)hold=active?bound(u+kg*(u-last),broadcast(.34)):hold;
        u=active?hold:u;
        V eff=p[7]==1.?s[11]:(p[7]==2.?s[12]:(p[7]==3.?s[13]:s[14]));
        s[14]=s[13];s[13]=s[12];s[12]=s[11];s[11]=u;
        filt+=p[10]*(eff-filt);
        V target=bound((filt-pos)*1000.,p[11]);
        vel+=bound(target-vel,.001*p[12]);
        pos+=.001*vel;
        V e=pos-a,inner=bound(p[0]/p[1]*e,broadcast(7.))-v;
        V raw=(cascade?p[1]*inner:p[0]*e-p[1]*v)+(pi?z:zero);
        V th=one-p[14]*heat;
        V lim=p[3]*(th>.6?th:broadcast(.6));
        V sat=bound(raw,lim);
        V dz=cascade?p[2]*.031*inner:p[2]*e;
        if(trace){
            for(int l=0;l<8;l++){
                double *ix=trace+9*((first+l)*ticks+t);
                ix[0]=a[l];ix[1]=i[l];ix[2]=q[l];ix[3]=raw[l];ix[4]=lim[l];
                ix[5]=v[l];ix[6]=z[l];ix[7]=eff[l];ix[8]=w[l];
            }
        }
        dz=(p[9]==0.)?dz+18.*(sat-raw):dz;
        dz=((p[9]==1.) & (dz*(raw-sat)>0.))?zero:dz;
        z=pi?z+.001*dz:z;
        z=(pi & (p[9]==2.))?bound(z,.25*lim):z;
        prev=older;older=last;last=a;
        for(int k=0;k<4;k++){
            i+=ka*(sat/.5994-i);
            V g,mu;
            for(int l=0;l<8;l++){
                g[l]=p[6][l]>0.?std::tanh((a[l]-q[l])/p[6][l]):1.;
                mu[l]=.08+.045*std::exp(-v[l]*v[l]/.0144);
            }
            V shaft=160.*(a-q-p[6]*g)+.28*g*g*(v-w);
            V cap=p[15]*mu*(one+p[13]*(v>=0.?one:-one));
            fr=(fr+dt*14.*v)/(one+dt*14.*mag(v)/cap);
            v+=dt*(.5994*i-shaft-fr-.012*v)/.0008766;
            w+=dt*shaft/p[4];
            a+=dt*v;q+=dt*w;
            heat+=dt*(.2975*i*i-.45*heat)/12.;
        }
        for(int l=0;l<8;l++)qout[(first+l)*ticks+t]=q[l];
    }
    for(int l=0;l<8;l++)for(int d=0;d<19;d++)end[(first+l)*19+d]=s[d][l];
}
}
extern "C" void rollout(int n,int ticks,int branches,int jobs,const double *init,const double *params,
                        const double *plan,const double *gain,double *trace,double *end,double *qout) {
    const int batch=n*branches;
    int first=0;
    for(;first+8<=batch;first+=8)
        vec14::batch(first,batch,ticks,branches,init,params,plan,gain,trace,end,qout);
    for(;first<batch;first++){
        int row=first/branches;
        p14_scalar(1,ticks,1,1,init+19*row,params+16*row,plan+ticks*first,gain+first,
                   trace?trace+9*ticks*first:nullptr,end+19*first,qout+ticks*first);
    }
}
extern "C" int p14_vector_lanes(){return 8;}
