// Packet-local approximation of the predictor only. The test plant is not compiled here.
extern "C" int step_read(const double* param, const double* coeff, const double* past,
    const double* command,const double* env,double* x,double* log,int sub,int refresh){
    if(sub<=0||refresh<=0||!param||!coeff||!past||!command||!env||!x)return -1;
    Motor p;
    std::memcpy(&p,param,sizeof(p));
    Rigid r{};
    V effort;
    double state[H];
    std::copy(x,x+30,state);
    std::copy(x+32,x+44,state+30);
    const double dt=.001/sub;
    double adjusted=-1.;
    for(int ms=0;ms<50;++ms){
        const double* e=env+16*ms;
        if(e[0]!=1.)return -2;
        const double gain=e[14]==0.?1.:e[14];
        if(gain!=adjusted){
            adjusted=gain;
            for(int j=0;j<6;++j)p.kp[j]=gain*param[30+j];
        }
        Contact terrain;
        std::memcpy(&terrain,e+2,sizeof(terrain));
        if(ms%refresh==0){
            shaft(p,state,effort);
            if(!r.reset(coeff,state,p.mass,effort,p.damping))return -3;
        }
        V effective;
        for(int j=0;j<6;++j)effective[j]=past[j]+(command[j]-past[j])*std::clamp(1.+ms-p.delay[j],0.,1.);
        double* row=log?log+ms*92:nullptr;
        for(int part=0;part<sub;++part){
            double dx[H],half[H];
            for(int mid=0;mid<2;++mid){
                const double* v=mid?half:state;
                Empirical contact=applied_force(r,v,terrain);
                contact.f-=e[1];
                Tape tape;
                rhs(p,r,v,effective,dx,tape,contact);
                if(row){
                    if(part==0&&mid==0){
                        std::copy(v,v+30,row);
                        std::copy(v+30,v+42,row+75);
                        std::copy(contact.tip,contact.tip+3,row+44);
                        std::copy(tape.torque,tape.torque+6,row+32);
                        row[50]=contact.f;
                    }
                    row[57]=std::max(row[57],contact.f);
                    for(int j=0;j<6;++j){
                        row[59+j]=std::max(row[59+j],std::abs(v[24+j]));
                        row[65+j]=std::max(row[65+j],std::abs(tape.torque[j]));
                    }
                }
                double* next=mid?state:half;
                const double scale=mid?dt:dt*.5;
                for(int j=0;j<H;++j)next[j]=state[j]+scale*dx[j];
            }
        }
    }
    for(double v:state)if(!std::isfinite(v)||std::abs(v)>1.e5)return -4;
    std::copy(state,state+30,x);
    std::copy(state+30,state+42,x+32);
    return 0;
}

#include <mujoco/mujoco.h>
namespace {
inline void reference_frame(const mjModel* m,mjData* d,int link,const double* tip_local,
                            const double* q,double* point,double* J){
    std::copy(q,q+6,d->qpos);
    std::fill(d->qvel,d->qvel+6,0.);
    mj_forward(m,d);
    const double* rot=d->xmat+9*link;
    for(int k=0;k<3;++k)point[k]=d->xpos[3*link+k]+rot[3*k]*tip_local[0]
                +rot[3*k+1]*tip_local[1]+rot[3*k+2]*tip_local[2];
    if(J)mj_jac(m,d,J,nullptr,point,link);
}
}
extern "C" int fast_reference(const mjModel* m,mjData* d,int link,const double* point,const double* origin,
                        const double* request,double* qr,double* b,double* Jz){
    if(m->nq!=6||m->nv!=6||link<1||link>=m->nbody)return 1;
    V q;
    std::copy(origin,origin+6,q);
    double target[3],j[18];
    for(int k=0;k<64;++k){
        for(int it=0;it<6;++it){
            reference_frame(m,d,link,point,q,target,j);
            double e[3],sq=0.;
            for(int r=0;r<3;++r){
                e[r]=request[k*200+r]-target[r];sq+=e[r]*e[r];
            }
            if(sq<1.e-18)break;
            double M[9],z[3];
            for(int r=0;r<3;++r)for(int s=0;s<3;++s)
                M[r*3+s]=product(j+6*r,j+6*s)+(r==s?4.e-6:0.);
            if(mju_cholFactor(M,3,1.e-14)!=3)return 2;
            mju_cholSolve(z,M,e,3);
            for(int i=0;i<6;++i)q[i]+=j[i]*z[0]+j[i+6]*z[1]+j[i+12]*z[2];
        }
        reference_frame(m,d,link,point,q,target,j);
        std::copy(q,q+6,qr+6*k);
        std::copy(d->qfrc_bias,d->qfrc_bias+6,b+6*k);
        std::copy(j+12,j+18,Jz+6*k);
    }
    return 0;
}
extern "C" int local_expansion(const mjModel* m,mjData* d,int link,const double* point,const double* q,double* out){
    if(m->nq!=6||m->nv!=6||link<1||link>=m->nbody)return 1;
    constexpr double h=.0004;
    auto frame=[&](double* vals,int a,double da,int b,double db){
        V x;
        std::copy(q,q+6,x);x[a]+=da;x[b]+=db;
        reference_frame(m,d,link,point,x,vals+42,nullptr);
        mj_fullM(m,vals,d->qM);
        std::copy(d->qfrc_bias,d->qfrc_bias+6,vals+36);
        for(int j=0;j<3;++j)vals[45+j]=vals[42+j]-.035*d->xmat[9*link+3*j];
    };
    frame(out,0,0.,0,0.);
    int id=7;
    double pos[F],neg[F],p[F],n[F],o[F],r[F];
    for(int i=0;i<6;++i){
        frame(pos,i,h,0,0.);frame(neg,i,-h,0,0.);
        for(int t=0;t<F;++t)out[(i+1)*F+t]=(pos[t]-neg[t])/(2.*h);
        for(int j=i;j<6;++j,++id){
            if(i==j){
                for(int t=0;t<F;++t)out[id*F+t]=(pos[t]-2.*out[t]+neg[t])/(h*h);
            }else{
                frame(p,i,h,j,h);frame(n,i,-h,j,-h);frame(o,i,h,j,-h);frame(r,i,-h,j,h);
                for(int t=0;t<F;++t)out[id*F+t]=.25*(p[t]+n[t]-o[t]-r[t])/(h*h);
            }
        }
    }
    return 0;
}
