// P19 offline benchmark. Preserve p11_step.cpp unmodified as a reference oracle.
#include "p11_step.cpp"

// Pre-tick motor/load angle, Iq and shaft torque; post-tick load angle and speed.
// aux: mean shaft torque, actual command, effort clipping, speed/accel clipping.
extern "C" void axis19(int n,int ticks,int branches,int steps,
    const double* init,const double* params,const double* mech,const double* external,
    const double* plan,const double* gain,double* trace,double* end,double* aux) {
    const double dt=.001/steps;
    for(int r=0;r<n*branches;r++) {
        int j=r/branches;
        const double *p=params+16*j, *b=mech+4*j;
        double *s=end+19*r;
        std::memcpy(s,init+19*j,19*sizeof(double));
        double &a=s[0], &v=s[1], &q=s[2], &w=s[3], &i=s[4], &z=s[5],
               &pos=s[6], &vel=s[7], &heat=s[8], &fr=s[9], &filt=s[10],
               &last=s[15], &hold=s[16], &older=s[17], &previous=s[18];
        const int mode=int(p[8]), aw=int(p[9]), delay=int(p[7]), law=int(b[2]);
        const double ka=1-std::exp(-6.283185307179586*p[5]*dt);
        for(int t=0;t<ticks;t++) {
            int ix=r*ticks+t;
            double u=plan[ix];
            if(gain[r]!=0.) {
                if(t%17==0) hold=clip(u+gain[r]*(u-last),.34);
                u=hold;
            }
            const double eff=s[10+delay],load=external[j*ticks+t];
            for(int d=14;d>11;d--) s[d]=s[d-1];
            s[11]=u;
            filt+=p[10]*(eff-filt);
            const double request=(filt-pos)*1000, target=clip(request,p[11]);
            double dv=target-vel;
            vel+=clip(dv,.001*p[12]);
            pos+=.001*vel;
            const double err=pos-a, inner=clip(p[0]/p[1]*err,7.)-v;
            const double raw=(mode==2?p[1]*inner:p[0]*err-p[1]*v)+(mode==0?0:z);
            const double lim=p[3]*std::max(.6,1.-p[14]*heat);
            const double sat=clip(raw,lim);
            if(mode!=0) {
                double dz=mode==2?p[2]*.031*inner:p[2]*err;
                if(aw==0) dz+=18.*(sat-raw);
                if(aw==1 && dz*(raw-sat)>0.) dz=0;
                z+=.001*dz;
                if(aw==2) z=clip(z,.25*lim);
            }
            previous=older; older=last; last=a;
            double* row=trace+6*ix;
            row[0]=a; row[1]=q; row[2]=i;
            double sum=0.;
            for(int m=0;m<steps;m++) {
                i+=ka*(sat/.5994-i);
                double g=p[6]>0?std::tanh((a-q)/p[6]):1.;
                double shaft=b[0]*(a-q-p[6]*g)+b[1]*g*g*(v-w);
                if(!m) row[3]=shaft;
                sum+=shaft;
                double cap=p[15]*(.08+.045*std::exp(-v*v/.0144))*(1.+p[13]*(v>=0?1.:-1.));
                if(law==3) cap*=std::max(.5,1.-b[3]*std::min(1.,std::abs(v)/3.));
                if(law==1) fr=cap*std::tanh(v/.03);
                else if(law==2) fr=0.;
                else fr=(fr+dt*14.*v)/(1.+dt*14.*std::abs(v)/cap);
                v+=dt*(.5994*i-shaft-fr-.012*v)/.0008766;
                w+=dt*(shaft-load)/p[4];
                a+=dt*v; q+=dt*w;
                heat+=dt*(.2975*i*i-.45*heat)/12.;
            }
            row[4]=q; row[5]=w;
            double *out=aux+5*ix;
            out[0]=sum/steps; out[1]=u; out[2]=raw!=sat;
            out[3]=request!=target; out[4]=std::abs(dv)>.001*p[12];
        }
    }
}
