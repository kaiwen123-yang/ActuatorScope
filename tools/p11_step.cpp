// Synthetic two-inertia servo. No device libraries. Row-major float64 ABI.
// Parameters: kp, kd, ki, limit, JL, bandwidth, gap, delay, servo, AW,
// command filter gain, speed, acceleration, asymmetric friction, thermal slope,
// Coulomb scale. State is after a tick except that trace stores pre-step values.
#include <algorithm>
#include <cmath>
#include <cstring>

static double clip(double x, double b) { return std::clamp(x, -b, b); }

// For a feedback branch plan[t] is the desired position, not the future
// realized feedback command. Command FIFO, reference ramp and heat are copied.
extern "C" void rollout(int n, int ticks, int branches, int jobs,
                        const double *init, const double *params,
                        const double *plan, const double *gain,
                        double *trace, double *end, double *qout) {
#pragma omp parallel for schedule(static) num_threads(jobs)
  for (int k=0;k<n*branches;k++) {
    int row=k/branches;
    const double *p=params+16*row;
    double *s=end+19*k;
    std::memcpy(s,init+19*row,19*sizeof(double));
    auto &a=s[0], &v=s[1], &q=s[2], &w=s[3], &i=s[4], &z=s[5],
         &pos=s[6], &vel=s[7], &heat=s[8], &fr=s[9], &filt=s[10],
         &last=s[15], &hold=s[16], &older=s[17], &previous=s[18];
    int mode=int(p[8]), aw=int(p[9]), delay=int(p[7]);
    const double dt=.00025, ka=1-std::exp(-6.283185307179586*p[5]*dt);
    for (int t=0;t<ticks;t++) {
      int ix=k*ticks+t;
      double u=plan[ix];
      if (gain[k]!=0) {
        if (t%17==0) hold=clip(u+gain[k]*(u-last),.34);
        u=hold;
      }
      double eff=s[10+delay];
      for (int d=14;d>11;d--) s[d]=s[d-1];
      s[11]=u;
      filt+=p[10]*(eff-filt);
      double target=clip((filt-pos)*1000,p[11]);
      vel+=clip(target-vel,.001*p[12]);
      pos+=.001*vel;
      double e=pos-a;
      double inner_error=clip(p[0]/p[1]*e,7.)-v;
      double raw=(mode==2?p[1]*inner_error:p[0]*e-p[1]*v)+(mode==0?0:z);
      double lim=p[3]*std::max(.6,1.-p[14]*heat);
      double sat=clip(raw,lim);
      double dz=mode==2?p[2]*.031*inner_error:p[2]*e;
      if (trace) {
        double *r=trace+ix*9;
        r[0]=a; r[1]=i; r[2]=q; r[3]=raw; r[4]=lim;
        r[5]=v; r[6]=z; r[7]=eff; r[8]=w;
      }
      if (mode!=0) {
        if (aw==0) dz+=18.*(sat-raw);
        if (aw==1 && dz*(raw-sat)>0.) dz=0;
        z+=.001*dz;
        if (aw==2) z=clip(z,.25*lim);
      }
      previous=older; older=last; last=a;
      for (int m=0;m<4;m++) {
        i+=ka*(sat/.5994-i);
        double g=p[6]>0?std::tanh((a-q)/p[6]):1.;
        double shaft=160.*(a-q-p[6]*g)+.28*g*g*(v-w);
        double cap=p[15]*(.08+.045*std::exp(-v*v/.0144))*(1.+p[13]*(v>=0?1.:-1.));
        fr=(fr+dt*14.*v)/(1.+dt*14.*std::abs(v)/cap);
        v+=dt*(.5994*i-shaft-fr-.012*v)/.0008766;
        w+=dt*shaft/p[4];
        a+=dt*v; q+=dt*w;
        heat+=dt*(.2975*i*i-.45*heat)/12.;
      }
      qout[ix]=q;
    }
  }
}
