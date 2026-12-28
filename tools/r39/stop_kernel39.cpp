// Offline one-axis prediction on pre-cut measurements. SI units, no device I/O.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>

namespace {
constexpr int Nh = 256;
constexpr double kt = .3459739511711113, R = 2.501880848390462;
constexpr double offset = .01499659309559756, delay = .010220594809412403;
constexpr double back = kt*kt/R, Fc = .011919956825702578;
constexpr double beta = 4096. / (6.283185307179586*256.*885.);
constexpr double twoPi = 6.283185307179586;
struct Obs {double t, u, q, v;};
struct Input {
    double length, rod, kp, voltage, mass, n;
    Obs past[Nh];
};
struct State {
    double z[3]{};
    int slip[3]{};
};
struct Plant {
    double J, grav, k, voltage;
    double drive(double u, double q) const {
        return std::clamp(k*(u-q),-voltage,voltage);
    }
};
struct Friction {
    // type 0: set-valued stop projection, 1: Dahl, 2: LuGre, 3: GMS.
    int type;
    bool load;
    double fc, rise, vs, visc, width, micro, attract, spread, power;
    double capacity(double v, double tm, double tg) const {
        double lo = fc, high = fc*rise;
        if (load) {
            lo += fc/Fc*std::abs(.10651211228971481*tg-.22781736172050673*tm);
            high += fc/Fc*std::abs(.14201808120858034*tg-1.4725366831870136e-8*tm);
            if (tm*tg < 0. && std::abs(tm)!=std::abs(tg))
                high += fc/Fc*(std::abs(tm)>std::abs(tg)
                         ? .00298581585293041*tg*tg : .00526632315329998*tm*tm);
        }
        if (type==1 || high==0.) return lo;
        double r = std::abs(v)/vs;
        if (r>7.) return lo;
        return lo+high*std::exp(-(power==2. ? r*r : std::pow(r,power)));
    }
    double advance(State &s, double v, double cap, double h) const {
        int dir = (v>0.)-(v<0.);
        if (type==1 || type==2) {
            double stiffness = fc/width;
            double dz = (dir*cap-s.z[0])*(-std::expm1(-stiffness*std::abs(v)*h/cap));
            s.z[0] += dz;
            return s.z[0]+(type==2 ? micro*dz/(stiffness*h) : 0.);
        }
        // GMS: stick until the directional threshold; relax in slip until reversal.
        double result = 0.;
        for (int i=0;i<3;++i) {
            double weight = i==1 ? .5 : .25;
            double zlim = weight*cap;
            double stiff = weight*fc/width*(i==0 ? spread : i==1 ? 1. : 1./spread);
            double &z = s.z[i];
            if (dir != s.slip[i]) s.slip[i]=0;
            if (dir && !s.slip[i]) {
                double candidate = z+h*stiff*v;
                if (candidate*dir >= zlim) {
                    s.slip[i] = dir;
                    if (z*dir < zlim) z = dir*zlim;
                } else z = candidate;
            }
            if (s.slip[i]) {
                z += (dir*zlim-z)*(-std::expm1(-h*fc/(attract*cap)));
            }
            result += z;
        }
        return result;
    }
};

void predict(const Input &r, const Friction &f, int init, double dt, double *out) {
    double volts = kt*r.voltage/R;
    Plant p{.001573222677933975+(r.mass+r.rod/3.)*r.length*r.length,
            (r.mass+.5*r.rod)*9.80665*r.length, volts*r.kp*beta, volts};
    State s;
    int n = int(r.n);
    if (f.type && init==0) {
        for (int j=1;j<n;++j) {
            const Obs &a=r.past[j-1], &b=r.past[j];
            double dx=b.q-a.q;
            if (std::abs(dx)<=twoPi/4096.+1.e-9) continue;
            double h=b.t-a.t, v=dx/h, q=(a.q+b.q)/2.;
            double cap=f.capacity(v,p.drive(a.u,q)-back*v,-p.grav*std::sin(q+offset));
            f.advance(s,v,cap,h);
        }
    }
    const Obs &last=r.past[n-1];
    double q=last.q,v=last.v,t=last.t;
    if (f.type && init==2) {
        double tm=p.drive(last.u,q)-back*v, tg=-p.grav*std::sin(q+offset);
        double cap=f.capacity(v,tm,tg);
        double z=std::clamp(tm+tg-f.visc*v,-cap,cap);
        if (f.type==3) {
            s.z[0]=s.z[2]=z/4.;
            s.z[1]=z/2.;
        } else s.z[0]=z;
    }
    // Only a known step and its preceding command. No future sensor or stop time.
    for(int j=1;j<=49;++j) {
        double end=.020*j;
        if (end<=last.t) {out[j-1]=q;continue;}
        while (t+1.e-12 < end) {
            bool old=t+1.e-12 < delay;
            double h=std::min(dt,end-t);
            if(old) h=std::min(h,delay-t);
            double force=p.drive(old?last.u:.75,q);
            double grav=-p.grav*std::sin(q+offset);
            double cap=f.capacity(v,force-back*v,grav);
            double momentum=p.J*v+h*(force+grav);
            if (!f.type) momentum-=std::clamp(momentum,-cap*h,cap*h);
            else momentum-=h*f.advance(s,v,cap,h);
            v=momentum/(p.J+h*(back+f.visc));
            q+=v*h;
            t+=h;
        }
        out[j-1]=q;
    }
}
} // namespace

extern "C" void rollout(const Input *records,int count,const double *x,
                        int code,int init,double dt,double *out) {
    static_assert(sizeof(Input)==sizeof(double)*(6+4*Nh));
    Friction f{code%4, code>=4, x[0],x[1],x[2],x[3],x[4],x[5],x[6],x[7],x[8]};
    for (int i=0;i<count;i++) predict(records[i],f,init,dt,out+49*i);
}
