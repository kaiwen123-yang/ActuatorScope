// DX contact forward plus action derivative, appended to a versioned local mechanics kernel.
// Fixed experiment clock: 1000..3199 ms, response begins at the first editable reference.
struct Contact {
    // h, K, c, convexity, spatial slope amplitude, centre, inverse length
    double h,k,c,b,rho,xc,scale;
};
struct Law {
    // Integral state plus tangential position feedback and additive six-vector of corrections.
    double igain,feedback,map[12],mass,noise[44][12];
};
struct Empirical {
    double f,g[6],gw[6],tip[3],lever[6];
};
inline Empirical applied_force(const Rigid& r,const double* q,const Contact& s){
    Empirical f={};
    V dq;
    for(int j=0;j<6;++j)dq[j]=q[12+j]-r.qc[j];
    for(int i=0;i<3;++i)f.tip[i]=r.tip[i]+product(r.J[i],dq);
    V normal;
    for(int j=0;j<6;++j){
        const double dy=product(r.hz[j],dq);
        normal[j]=r.J[2][j]+dy;
        f.tip[2]+=.5*dy*dq[j];
        f.lever[j]=r.J[2][j]+product(r.additional[j],dq);
    }
    const double depth=s.h-f.tip[2];
    if(depth<=0.)return f;
    const double a=s.rho==0.?0.:std::tanh((f.tip[0]-s.xc)*s.scale);
    const double K=s.k*(1.+s.rho*a);
    const double compression=depth*(1.+s.b*depth/.003);
    const double speed=product(normal,q+18);
    const double force=K*compression-s.c*speed;
    if(force<=0.)return f;
    f.f=force;
    const double dfd=K*(1.+2.*s.b*depth/.003);
    const double dfx=s.k*s.rho*(1.-a*a)*s.scale*compression;
    for(int j=0;j<6;++j){
        f.g[j]=dfx*r.J[0][j]-dfd*normal[j]-s.c*product(r.hz[j],q+18);
        f.gw[j]=-s.c*normal[j];
    }
    return f;
}

struct PressureMoments {
    double v[31]={};
    double g[30][48]={};
    int loss=0;
    void values(double* out,double* gradient){
        for(int k=0;k<31;++k){
            const bool avg=k<4||(k>=6&&k<18);
            const double n=(k==1||k==3)?1300.:2200.;
            out[k]=avg?std::sqrt(v[k]/n):v[k];
            if(!gradient||k>=30)continue;
            const double d=avg?1./(n*std::max(1.e-14,out[k])):1.;
            for(int l=0;l<48;++l)gradient[k*48+l]=d*g[k][l];
        }
        out[30]=loss/1300.;
    }
};
template<int K> int solve_contact(const Motor& p,const Contact& env,const Law& law,
    const double* coeff,const double* goals,const double* policies,const double* basis,const double* last,
    const double* x0,double i0,int sub,int refresh,double* out,double* grad,double* peak,double* log){
    // The first three coordinates of each goal are xyz. z is a nominal reference only.
    static_assert(K==0||K==48);
    Grad<K==0?8:48> v;
    if constexpr(K)v.init();
    PressureMoments sums;
    double state[H],prev[6],I=i0;
    std::copy(x0,x0+H,state);std::copy(last,last+6,prev);
    alignas(64) double dI[48]={};
    Rigid r{};
    V shaft0;
    const double dt=.001/sub;
    for(int n=0;n<44;++n){
        const double *policy=policies+12*n,*goal=goals+50*4*n;
        const double *C=coeff+n*CC;
        shaft(p,state,shaft0);
        if(!r.reset(C,state,p.mass,shaft0,p.damping))return 1;
        V error,Jmeas;
        const double* noise=law.noise[n];
        for(int j=0;j<6;++j){
            error[j]=r.gravity[j]+(law.mass-p.mass)*r.unitg0[j]-p.kt[j]*(state[j+24]+noise[j+6]);
            error[j]+=product(r.gravq[j],noise)+(law.mass-p.mass)*product(r.unitq[j],noise);
            Jmeas[j]=r.J[2][j]+product(r.hz[j],noise);
        }
        const double den=product(Jmeas,Jmeas)+1.e-8;
        const double estimated=product(Jmeas,error)/den;
        const bool hold=n<34;
        const double drive=law.igain*(estimated-goal[3]);
        const double unsat=.992*I+std::clamp(drive,-.38,.38);
        I=hold?std::clamp(unsat,-2.8,2.8):.72*I;
        if constexpr(K){
            V dfdq,dfdi;
            for(int j=0;j<6;++j){
                double q=0.;
                for(int s=0;s<6;++s){
                    q+=r.hz[j][s]*(error[s]-2.*estimated*Jmeas[s])+Jmeas[s]*(r.gravq[s][j]+(law.mass-p.mass)*r.unitq[s][j]);
                }
                dfdq[j]=q/den;dfdi[j]=-p.kt[j]*Jmeas[j]/den;
            }
            const double keep=hold?(abs(unsat)<2.8?.992:0.):.72;
            const double slope=hold&&abs(unsat)<2.8&&abs(drive)<.38?law.igain:0.;
            for(int l=0;l<K;++l){
                double y=0.;
                for(int j=0;j<6;++j)y+=dfdq[j]*v.x[12+j][l]+dfdi[j]*v.x[24+j][l];
                dI[l]=keep*dI[l]+slope*y;
            }
        }
        double u[6];
        for(int j=0;j<6;++j){
            const double a0=law.feedback*law.map[2*j],a1=law.feedback*law.map[2*j+1];
            const double raw=policy[j]+I*policy[6+j]+a0*(goal[0]-r.tip[0]-product(r.J[0],noise))+a1*(goal[1]-r.tip[1]-product(r.J[1],noise));
            const double clip1=std::clamp(raw,prev[j]-.025,prev[j]+.025);
            u[j]=std::clamp(clip1,p.origin[j]-.12,p.origin[j]+.12);
            if constexpr(K){
                std::copy(v.u[j],v.u[j]+K,v.past[j]);
                if(u[j]!=clip1){setzero(v.u[j],K);continue;}
                if(clip1!=raw)continue;
                for(int l=0;l<K;++l){
                    double y=dI[l]*policy[j+6];
                    for(int s=0;s<6;++s)y-=(a0*r.J[0][s]+a1*r.J[1][s])*v.x[12+s][l];
                    v.u[j][l]=y;
                }
                for(int k=0;k<8;++k)v.u[j][6*k+j]+=basis[n*8+k];
            }
        }
        for(int m=0;m<50;++m){
            const int time=n*50+m;
            const double* ref=goals+4*time;
            if(m&&m%refresh==0){
                shaft(p,state,shaft0);
                if(!r.reset(C,state,p.mass,shaft0,p.damping))return 2;
            }
            double ue[6];
            for(int j=0;j<6;++j)ue[j]=prev[j]+(u[j]-prev[j])*std::clamp(1.+m-p.delay[j],0.,1.);
            if constexpr(K)v.command(p,prev,u,m);
            for(int b=0;b<sub;++b){
                double dx[H],half[H];
                for(int mid=0;mid<2;++mid){
                    const double* x=mid?half:state;
                    const bool frame=mid==0&&b==0;
                    const Empirical f=applied_force(r,x,env);
                    Tape tape;
                    rhs(p,r,x,ue,dx,tape,f);
                    const auto* q=mid?v.mid:v.x;
                    if constexpr(K)v.apply(p,r,x,ue,tape,q,f);
                    if(frame){
                        const double e=f.f-ref[3],x0err=(f.tip[0]-ref[0])*1000.,x1err=(f.tip[1]-ref[1])*1000.;
                        const double xerr=x0err*x0err+x1err*x1err;
                        sums.v[0]+=e*e;sums.v[2]+=xerr;
                        if(time<1300){
                            sums.v[1]+=e*e;sums.v[3]+=xerr;
                            sums.loss+=int(f.f<.10);
                        }
                        if(log){
                            double* a=log+time*32;
                            a[0]=f.f;a[1]=estimated;a[2]=I;
                            std::copy(f.tip,f.tip+3,a+3);std::copy(u,u+6,a+6);
                            std::copy(x+24,x+30,a+12);std::copy(tape.torque,tape.torque+6,a+18);
                            std::copy(x+12,x+18,a+24);
                        }
                        if constexpr(K){
                            V dxy;
                            for(int j=0;j<6;++j)dxy[j]=1000.*(x0err*r.J[0][j]+x1err*r.J[1][j]);
                            for(int l=0;l<K;++l){
                                double xy=0.;for(int j=0;j<6;++j)xy+=dxy[j]*q[12+j][l];
                                const double force=e*v.press[l];
                                sums.g[0][l]+=force;sums.g[2][l]+=xy;
                                if(time<1300){sums.g[1][l]+=force;sums.g[3][l]+=xy;}
                            }
                        }
                        if(time>=1900 && f.f>sums.v[5]){
                            sums.v[5]=f.f;
                            if constexpr(K)std::copy(v.press,v.press+K,sums.g[5]);
                        }
                    }
                    if(f.f>sums.v[4]){
                        sums.v[4]=f.f;
                        if constexpr(K)std::copy(v.press,v.press+K,sums.g[4]);
                    }
                    if constexpr(K){
                        double* a=peak+(time/10)*13*49;
                        if(f.f>a[0]){a[0]=f.f;std::copy(v.press,v.press+K,a+1);}
                    }
                    for(int k=0;k<12;++k){
                        const double y=k<6?x[24+k]:tape.torque[k-6];
                        const double* z=k<6?q[24+k]:v.tm[k-6];
                        if(frame){
                            sums.v[6+k]+=y*y;
                            if constexpr(K)for(int l=0;l<K;++l)sums.g[6+k][l]+=y*z[l];
                        }
                        if(abs(y)>sums.v[18+k]){
                            sums.v[18+k]=abs(y);
                            if constexpr(K)for(int l=0;l<K;++l)sums.g[18+k][l]=sign(y)*z[l];
                        }
                        if constexpr(K){
                            double* a=peak+((time/10)*13+k+1)*49;
                            if(abs(y)>a[0]){
                                a[0]=abs(y);for(int l=0;l<K;++l)a[l+1]=sign(y)*z[l];
                            }
                        }
                    }
                    const double step=mid?dt:.5*dt;
                    if constexpr(K){
                        auto* dest=mid?v.x:v.mid;
                        for(int j=0;j<H;++j)for(int l=0;l<K;++l)dest[j][l]=v.x[j][l]+step*v.dx[j][l];
                    }
                    double *dest=mid?state:half;
                    for(int j=0;j<H;++j)dest[j]=state[j]+step*dx[j];
                }
            }
        }
        std::copy(u,u+6,prev);
        for(double x:state)if(!std::isfinite(x)||abs(x)>1e5)return 4;
    }
    sums.values(out,grad);
    return 0;
}
}
extern "C" int touchsolve(const double* par,const double* mat,const double* law,const double* coeff,
    const double* target,const double* policies,const double* basis,const double* last,const double* x,
    double i0,int sub,int refresh,double* out,double* jac,double* peak,double* log){
    if(!par||!mat||!law||!coeff||!target||!policies||!last||!x||!out||sub<1||refresh<1)return -1;
    Motor p;Contact a;Law h;
    std::memcpy(&p,par,sizeof(p));std::memcpy(&a,mat,sizeof(a));std::memcpy(&h,law,sizeof(h));
    #define STEP(N0) return solve_contact<N0>(p,a,h,coeff,target,policies,basis,last,x,i0,sub,refresh,out,jac,peak,log)
    if(jac&&peak&&basis){STEP(48);}
    STEP(0);
}
