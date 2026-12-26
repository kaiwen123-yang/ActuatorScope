// State-only propagation for already issued commands. Uses the identical reduced transition.
#include "latent38.cu"
__global__ void follow(int n,int W,int h,const float *z,const float *old,const float *cmd,float *out){
    int idx=blockIdx.x*blockDim.x+threadIdx.x;
    if(idx>=n*W)return;
    int arm=idx/W;
    const float *p=z+idx*24;
    X x={p[0],p[1],p[2],p[3],p[4],p[5],p[6],p[7]};
    Motor m={p[8],p[9],p[10],p[11],p[12],p[13],p[14],p[15],p[16],p[17],p[18],p[19],
             p[20],p[21],p[22],p[23]};
    float previous=old[arm];
    for(int k=0;k<h;k++){
        float u=cmd[arm*h+k];
        #pragma unroll 1
        for(int r=0;r<20;r++){
            D v=previous+(u-previous)*clip(float(r+1)-m.tx,0.f,1.f);
            const X mid=x.plus(m.rhs(x,v),.0005f);
            x=x.plus(m.rhs(mid,v),.001f);
        }
        previous=u;
    }
    float *v=out+idx*24;
    v[0]=x.a.v;v[1]=x.v.v;v[2]=x.q.v;v[3]=x.w.v;v[4]=x.i.v;v[5]=x.r.v;v[6]=x.z.v;v[7]=x.h.v;
    for(int j=8;j<24;j++)v[j]=p[j];
}
extern "C" int skip_observations(int n,int W,int h,const float *z,const float *old,const float *cmd,
                                 float *out,cudaStream_t stream){
    follow<<<(n*W+127)/128,128,0,stream>>>(n,W,h,z,old,cmd,out);
    return int(cudaGetLastError());
}
