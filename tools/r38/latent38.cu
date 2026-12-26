// Reduced forward actuator. One physical trajectory per (history, candidate, hypothesis).
// This kernel contains no inverse simulation, identifiers or measured future observations.
#include <cuda_runtime.h>
#include <math.h>
struct D {
    float v,d;
    __device__ D(float a=0.f,float b=0.f):v(a),d(b){}
};
__device__ inline D operator+(D a,D b){return {a.v+b.v,a.d+b.d};}
__device__ inline D operator-(D a,D b){return {a.v-b.v,a.d-b.d};}
__device__ inline D operator*(D a,D b){return {a.v*b.v,a.d*b.v+a.v*b.d};}
__device__ inline D operator/(D a,D b){float q=a.v/b.v;return {q,(a.d-q*b.d)/b.v};}
__device__ inline D mag(D a){return {fabsf(a.v),a.v>0.f?a.d:(a.v<0.f?-a.d:0.f)};}
__device__ inline D lo(D a,D b){return a.v<b.v?a:b;}
__device__ inline D hi(D a,D b){return a.v>b.v?a:b;}
__device__ inline D clip(D a,D b,D c){return lo(hi(a,b),c);}
struct X {
    D a,v,q,w,i,r,z,h;
    __device__ X plus(const X &s,float d) const {
        return {a+d*s.a,v+d*s.v,q+d*s.q,w+d*s.w,i+d*s.i,r+d*s.r,z+d*s.z,h+d*s.h};
    }
};
struct Motor {
    D j,k,b,c,f,l,tx,rx,eta,asym,hard,dragforce,pole,limit,drag,external;
    __device__ D torque(const X& x) const {
        D gap=x.a-x.q;
        D e=gap-clip(gap,(0.f-b)*(1.f-asym),b*(1.f+asym));
        D normal=k*e*(1.f+hard*lo(e*e*1.e4f,4.f));
        return normal+c*lo(mag(e)/.0006f,1.f)*(x.v-x.w);
    }
    __device__ X rhs(const X& x,D u) const {
        D s=torque(x);
        D r=clip((22.f*(x.r-x.a)-.17f*x.v)/.60f,0.f-limit,limit);
        D slip=mag(x.w), relax=l/(1.f+100.f*x.w*x.w);
        // Two bristles only. No explicit coupling to the method used to estimate inertia.
        D dry=f*((1.f-eta)*x.z+eta*x.h)*(1.f+dragforce*lo(mag(s),2.f));
        return {x.v,(.60f*x.i-s-.025f*x.v)/.00145f,
            x.w,(s-.055f*x.w-dry-drag*x.w*slip-external)/j,
            800.f*(r-x.i)-12.f*x.v,pole*(u-x.r),
            (x.w-slip*x.z)/.014f-relax*x.z,
            (x.w-slip*x.h)/.045f-.13f*relax*x.h};
    }
};
__device__ float quant(float x,float unit){return nearbyintf(x/unit)*unit;}
__device__ float bounded(float v,float a,float b){return fmaxf(a,fminf(b,v));}

template<bool grad,bool feedback>
__global__ void dynamics(int n,int k,int W,int h,const float *latent,const float *original,
                         const float *actions,const float *packet,const float *targets,const float *laws,
                         float *out,const float *adj,float *derivative){
    const int index=blockIdx.x*blockDim.x+threadIdx.x;
    const int traj=grad?index/24:index;
    if(traj>=n*k*W)return;
    const int lane=grad?index%24:-1;
    const int world=traj%W,which=traj/W,arm=which/k,plan=which%k;
    const float *x0=latent+(arm*W+world)*24;
    #define P(a) D(x0[a],lane==a?1.f:0.f)
    X x={P(0),P(1),P(2),P(3),P(4),P(5),P(6),P(7)};
    Motor m={P(8),P(9),P(10),P(11),P(12),P(13),P(14),P(15),P(16),P(17),P(18),P(19),
             P(20),P(21),P(22),P(23)};
    #undef P
    float previous=original[arm],mem=0.f,angle=0.f,vel=0.f,amps=0.f;
    if(feedback){
        angle=packet[3*arm];vel=packet[3*arm+1];amps=packet[3*arm+2];
    }
    float accum=0.f;
    for(int t=0;t<h;t++){
        float u=actions[which*h+t];
        if(feedback){
            const float *a=laws+plan*5;
            float ref=targets[arm*h+t],e=ref-angle;
            float pending=bounded(mem+.020f*a[2]*e,-.026f,.026f);
            float guess=ref+a[0]*e-a[1]*vel-a[3]*tanhf(amps)+u+pending;
            u=bounded(guess,fmaxf(previous-a[4],-.15f),fminf(previous+a[4],.15f));
            if((guess-u)*e<=0.f)mem=pending;
        }
        D A=x.a,V=x.v,I=x.i;
        float sp=0.f,ip=0.f,ii=0.f,ss=0.f;
        if(!grad){
            ip=fabsf(x.i.v);sp=fabsf(m.torque(x).v);
            ii=.5f*ip*ip;ss=.5f*sp*sp;
        }
        #pragma unroll 1
        for(int r=0;r<20;r++){
            D drive=previous+(u-previous)*clip(float(r+1)-m.tx,0.f,1.f);
            X mid=x.plus(m.rhs(x,drive),.0005f);
            X nxt=x.plus(m.rhs(mid,drive),.001f);
            D take=clip(float(20-r)-m.rx,0.f,1.f);
            A=A+take*(nxt.a-x.a);V=V+take*(nxt.v-x.v);I=I+take*(nxt.i-x.i);
            x=nxt;
            if(!grad){
                float current=x.i.v,shaft=m.torque(x).v;
                sp=fmaxf(sp,fabsf(shaft));ip=fmaxf(ip,fabsf(current));
                const float scale=r==19?.5f:1.f;
                ii+=scale*current*current;ss+=scale*shaft*shaft;
            }
        }
        D torque=m.torque(x);
        if(grad){
            const float *b=adj+6*(traj*h+t);
            accum+=b[0]*A.d+b[1]*V.d+b[2]*I.d+b[3]*x.q.d+b[4]*torque.d+b[5]*x.i.d;
        }else{
            float *p=out+11*(traj*h+t);
            p[0]=u;p[1]=A.v;p[2]=V.v;p[3]=I.v;p[4]=x.q.v;p[5]=torque.v;p[6]=x.i.v;
            p[7]=ip;p[8]=ii*.05f;p[9]=sp;p[10]=ss*.05f;
            if(feedback){
                angle=quant(A.v,.0017453292519943296f);
                vel=quant(V.v,.012466637514245211f);
                amps=quant(I.v,.01f);
            }
        }
        previous=u;
    }
    if(grad)derivative[index]=accum;
}
extern "C" int advance_latent(int n,int k,int w,int h,int mode,const float *z,const float *prev,
     const float *cmd,const float *y,const float *target,const float *law,
     float *out,const float *adj,float *d,cudaStream_t stream){
    if(n<=0||k<=0||h<=0||w<=0||mode<0||mode>2)return -1;
    int count=n*k*w*(mode==2?24:1);
    #define RUN(A,B) dynamics<A,B><<<(count+127)/128,128,0,stream>>>(n,k,w,h,z,prev,cmd,y,target,law,out,adj,d)
    if(mode==0){ RUN(false,false); }
    if(mode==1){ RUN(false,true); }
    if(mode==2){ RUN(true,false); }
    #undef RUN
    return int(cudaGetLastError());
}
