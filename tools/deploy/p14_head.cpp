// Batch-one scalar reference for the exported paired action readouts.
// No heap allocation, framework, GPU calls or contact with a device.
#include "p14_inputs.cpp"

namespace head14 {
using namespace small14;
constexpr int D=16;
enum Kind {Fork, Plain, GRU, Shift, Uniform, Static, NoTail, Fixed};
using Vec=float[D];
float sigmoid(float x){return 1.f/(1.f+std::exp(-x));}
template<int n>
void silu(float *x){for(int i=0;i<n;i++)x[i]*=sigmoid(x[i]);}
template<int n>
float dot(const float *x,const float *y) {
    float s=0;
    for(int i=0;i<n;i++)s+=x[i]*y[i];
    return s;
}
template<int in,int out>
void linear(const float *w,const float *x,float *y) {
    for(int i=0;i<out;i++) y[i]=dot<in>(w+in*i,x)+w[in*out+i];
}
void norm(const float *w,const float *x,float *y) {
    float mu=0.,sd=0.;
    for(int i=0;i<D;i++)mu+=x[i]/D;
    for(int i=0;i<D;i++)sd+=(x[i]-mu)*(x[i]-mu)/D;
    float inv=1.f/std::sqrt(sd+1.e-5f);
    for(int i=0;i<D;i++)y[i]=(x[i]-mu)*inv*w[i]+w[i+D];
}
void soft(float *x,const bool *mask=nullptr){
    float best=-1.e30f,total=0;
    for(int i=0;i<nh;i++){
        if(mask && !mask[i])x[i]=-1.e4f;
        best=std::max(best,x[i]);
    }
    for(int i=0;i<nh;i++){x[i]=std::exp(x[i]-best);total+=x[i];}
    for(int i=0;i<nh;i++)x[i]/=total;
}
void recurrent(const float *w,Vec *h){
    float state[16]{};
    for(int t=0;t<nh;t++){
        float a[48],b[48];
        for(int j=0;j<48;j++){
            a[j]=dot<16>(w+800+j*D,h[t])+w[2336+j];
            b[j]=dot<16>(w+1568+j*D,state)+w[2384+j];
        }
        for(int j=0;j<D;j++){
            float r=sigmoid(a[j]+b[j]);
            float u=sigmoid(a[16+j]+b[16+j]);
            float n=std::tanh(a[32+j]+r*b[32+j]);
            state[j]=h[t][j]=(1-u)*n+u*state[j];
        }
    }
}
void transformer(const float *w,Vec *h,const bool *mask){
    float qkv[nh][48],temp[D];
    for(int t=0;t<nh;t++){
        norm(w+800,h[t],temp);linear<16,48>(w+832,temp,qkv[t]);
    }
    for(int t=0;t<nh;t++){
        float logits[nh],pool[D]{},ff[32];
        for(int l=0;l<nh;l++)logits[l]=dot<16>(qkv[t],qkv[l]+16)*.25f;
        soft(logits,mask);
        for(int l=0;l<nh;l++)for(int k=0;k<D;k++)pool[k]+=logits[l]*qkv[l][32+k];
        linear<16,16>(w+1648,pool,temp);
        for(int k=0;k<D;k++)h[t][k]+=temp[k];
        norm(w+2992,h[t],temp);linear<16,32>(w+1920,temp,ff);
        silu<32>(ff);linear<32,16>(w+2464,ff,temp);
        for(int k=0;k<D;k++)h[t][k]+=temp[k];
    }
}
int decide(int kind,const float *w,const float *x,const double *bill,float *score,float margin) {
    Vec h[nh],key[nh];
    bool mask[nh];
    const float *emb=w+(kind==Static?144:0);
    for(int t=0;t<nh;t++){
        mask[t]=x[t*dim+6]>0;
        linear<24,16>(emb,x+t*dim,h[t]);silu<D>(h[t]);
    }
    int offset=3024;
    if(kind==GRU){recurrent(w,h);offset=2432;}
    else if(kind==Static){
        Vec delta[nh]{};
        for(int t=0;t<nh;t++){
            float z[nh];std::copy(w+nh*t,w+nh*(t+1),z);soft(z);
            for(int l=0;l<nh;l++)for(int k=0;k<D;k++)delta[t][k]+=z[l]*h[l][k];
        }
        for(int t=0;t<nh;t++)for(int k=0;k<D;k++)h[t][k]+=delta[t][k];
        offset=944;
    } else transformer(w,h,mask);
    for(int t=0;t<nh;t++)linear<16,16>(w+offset,h[t],key[t]);
    int old=std::min_element(bill,bill+acts)-bill;
    for(int j=0;j<acts;j++){
        float joined[33]{},p[nh],energy=0.f,mid[24];
        linear<24,16>(emb+400,x+288+j*dim,joined);silu<16>(joined);
        const float *z=x+456+j*nh;
        for(int k=0;k<nh;k++)energy+=z[k]*z[k];
        for(int k=0;k<nh;k++){
            p[k]=dot<16>(joined,key[k])*.25f;
            if(kind==Uniform)p[k]=0;
            if(kind==Fork || kind==Shift || kind==NoTail || kind==Fixed) {
                float v=z[kind==Shift?(k+9)%nh:k];
                p[k]+=.5f*std::log1p(v*v/(energy/nh+1.e-5f));
            }
        }
        soft(p,mask);
        for(int t=0;t<nh;t++)if(mask[t]){
            for(int k=0;k<D;k++)joined[k+D]+=p[t]*h[t][k];
            joined[32]+=p[t]*z[t];
        }
        linear<33,24>(w+offset+272,joined,mid);silu<24>(mid);
        linear<24,1>(w+offset+1088,mid,score+j);
        score[j]+=std::log1p(4.f*(float(bill[j])-float(bill[old])));
    }
    int j=std::min_element(score,score+acts)-score;
    float best=score[j];
    if(score[old]-best<=margin)return old;
    // Resolve only sub-1e-4 output-score ambiguity by the original FP64
    // physical estimate. No tolerance is applied to the physical plan itself.
    for(int k=0;k<acts;k++)
        if(score[k]<=best+1.e-4f && (bill[k]<bill[j] || (bill[k]==bill[j] && k<j)))j=k;
    return j;
}
}
extern "C" int p14_select(void *context,int kind,const float *w,float margin,float *score) {
    float x[540];double bill[7];int pair[7];
    if(small14::encode(*static_cast<p13::Planner*>(context),x,bill,pair)<0 || kind<0 || kind>7)return -1;
    int j=head14::decide(kind,w,x,bill,score,margin);
    return pair[j];
}
extern "C" void p14_batch(int n,int kind,const float *w,const float *x,const double *bill,
                          float margin,float *score,int *act) {
    for(int i=0;i<n;i++) act[i]=head14::decide(kind,w,x+540*i,bill+7*i,score+7*i,margin);
}
