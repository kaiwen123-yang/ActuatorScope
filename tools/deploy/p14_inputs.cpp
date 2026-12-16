// Compact decisions on an already updated GN4-49 posterior. No simulator truth.
#include "p13_core.cpp"

namespace small14 {
constexpr int nh=12, dim=24, acts=7, worlds=4;
using Model14=p13::Planner;
double squash(double x){return x/(1.+std::abs(x));}

// Logs and signed projections are bounded before the learned operator.
int encode(const Model14 &p, float *features,double *bill,int *pairs) {
    if(p.nm!=4 || p.nv!=1 || p.seven || p.time<0) return -1;
    float *H=features, *Q=H+nh*dim,*cov=Q+acts*dim;
    double loss[nh][worlds]{},mean_loss[nh]{},latest=0,latest_i=0;
    double w[worlds];
    for(int m=0;m<worlds;m++) w[m]=p.weight[m];
    for(int b=0;b<nh;b++){
        double v[dim]{},valid=0;
        for(int k=10*b;k<10*b+10;k++){
            auto &r=p.rx[120+p.time+k];
            v[0]+=r[0]*.4;
            if(r[4]!=0. || r[3]<0.) continue;
            latest=r[1];latest_i=r[5];
            v[1]+=4*r[1];v[2]+=r[2]/8.;v[3]+=r[5]/5.;
            v[4]+=4*(r[0]-r[1]);v[5]+=r[3]*250.;valid++;
            for(int m=0;m<worlds;m++) {
                double a=p.innov[m][k][0],c=p.innov[m][k][1];
                v[8+2*m]+=a;v[9+2*m]+=c;
                loss[b][m]+=robust(a)+robust(c);
            }
        }
        double z=std::max(1.,valid);
        for(int j=1;j<6;j++) v[j]/=z;
        v[6]=.1*valid;v[7]=(b-5.5)/6.;
        for(int m=0;m<worlds;m++) {
            loss[b][m]/=(2*z);
            mean_loss[b]+=w[m]*loss[b][m];
            v[8+2*m]=std::asinh(v[8+2*m]/z)/4.;
            v[9+2*m]=std::asinh(v[9+2*m]/z)/4.;
            v[16+m]=std::log1p(loss[b][m])/4.;
            v[20+m]=w[m];
        }
        for(int j=0;j<dim;j++) H[b*dim+j]=float(v[j]);
    }
    int anchor=0;
    for(int a=0;a<acts;a++){
        bill[a]=1e50;
        for(int j=a*7;j<a*7+7;j++){
            double u=0.;
            for(int m=0;m<worlds;m++)u+=w[m]*p.raw[m][j];
            if(u<bill[a]) {bill[a]=u;pairs[a]=j;}
        }
        if(bill[a]<bill[anchor]) anchor=a;
    }
    const int best=pairs[anchor],t=p.time;
    for(int a=0;a<acts;a++){
        int j=pairs[a];
        double v[dim]{};
        double diff=bill[a]-bill[anchor],spread=0;
        double D[worlds];
        for(int m=0;m<worlds;m++){
            D[m]=p.raw[m][j]-p.raw[m][best]-diff;
            spread+=w[m]*D[m]*D[m];
            v[12+m]=std::asinh(D[m])*.25;
        }
        v[0]=t/200.; v[1]=p.old.gains[a];v[2]=p.old.gains[j%7];
        v[3]=4*p.ref(t);v[4]=4*latest;v[5]=latest_i/5.;
        v[6]=10*(p.request(a,t)-p.ref(t));v[7]=10*(p.request(a,t+16)-p.ref(t+16));
        v[8]=squash(diff);v[9]=std::log1p(diff)*.25;
        v[10]=std::log1p(bill[a])*.2;v[11]=std::log1p(spread)*.2;
        for(int k=0;k<4;k++){
            int step=std::min(199-t,16+k*17);
            double deviation=0,delta=0;
            for(int m=0;m<worlds;m++){
                deviation+=w[m]*(p.base[m][j][step]-1000*p.ref(t+step));
                delta+=w[m]*(p.base[m][j][step]-p.base[m][best][step]);
            }
            v[16+k]=std::asinh(deviation*.1)*.25;
            v[20+k]=std::asinh(delta)*.25;
        }
        for(int k=0;k<dim;k++) Q[a*dim+k]=float(v[k]);
        for(int b=0;b<nh;b++){
            // d E[candidate cost - anchor cost] / d block precision.
            double total=0.;
            for(int m=0;m<worlds;m++)
                total-=w[m]*D[m]*(loss[b][m]-mean_loss[b]);
            cov[a*nh+b]=float(std::asinh(total)*.25);
        }
    }
    return anchor;
}

int finite(const Model14 &p) {
    int answer=0;
    double best=1e50;
    for(int j=0;j<49;j++) {
        double score=0.;
        for(int m=0;m<worlds;m++){
            double u=0.;
            for(int k=0;k<200-p.time;k++) {
                const double e=p.base[m][j][k]-1000.*p.ref(k+p.time);
                u+=e*e;
            }
            score+=p.weight[m]*std::sqrt(u/(200-p.time));
        }
        if(score<best) {best=score;answer=j;}
    }
    return answer;
}
}
extern "C" int p14_inputs(void *context,float *features,double *bill,int *pairs) {
    return small14::encode(*static_cast<p13::Planner*>(context),features,bill,pairs);
}
extern "C" int p14_finite(void *context) {
    return small14::finite(*static_cast<p13::Planner*>(context));
}
