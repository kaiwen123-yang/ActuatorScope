// Conditional load envelopes. A candidate's trajectory keeps its own synthetic observations.
// Orientation is explicitly unconstrained. No hardware IO.
namespace {
void damped_inverse(const double* J,const double* b,double* v){
    double L[9]={},r[3],z[3];
    for(int i=0;i<3;++i)for(int j=0;j<=i;++j){
        double y=i==j?.0004:0.;
        for(int k=0;k<6;++k)y+=J[6*i+k]*J[6*j+k];
        for(int k=0;k<j;++k)y-=L[3*i+k]*L[3*j+k];
        L[3*i+j]=i==j?std::sqrt(y):y/L[3*j+j];
    }
    for(int i=0;i<3;++i){
        double y=b[i];
        for(int j=0;j<i;++j){y-=L[3*i+j]*r[j];}r[i]=y/L[3*i+i];
    }
    for(int i=2;i>=0;--i){
        double y=r[i];
        for(int j=i+1;j<3;++j){y-=L[3*j+i]*z[j];}z[i]=y/L[3*i+i];
    }
    for(int i=0;i<6;++i)v[i]=J[i]*z[0]+J[i+6]*z[1]+J[i+12]*z[2];
}
}
extern "C" int tension(const mjModel* m,mjData* d,const mjModel* ctrl,mjData* info,
   int link,int sub,int count,int both,
   const double* par,const double* q0,const double* a0,const double* g0,
   const double* point,const double* rest,const double* rotation,const double* x0,
   const double* initial,const double* history,const double* env,const double* wanted,
   const double* pose,const double* axis,const double* center,const double* delay,double* dest){
    if(m->nv!=6||ctrl->nv!=6||link<1||sub<1||count<1)return 1;
    // From 1500 through 4399 inclusive. Prefix to 3100 is common to both release variants.
    for(int trial=0;trial<count;++trial){
        double x[44],prev[6],I=history[0],prior=history[1],record[50*92],tape[300];
        std::copy(x0,x0+44,x);std::copy(initial,initial+6,prev);
        bool stop=history[2]>0.;
        double* out=dest+trial*2*28;
        std::fill(out,out+56,0.);
        out[20]=4400.;
        double saved[44],saved_u[6],isave=0.,fsave=0.;
        bool stopsave=false;
        for(int mode=0;mode<=both;++mode){
            double* row=out+mode*28;
            if(mode){
                std::copy(saved,saved+44,x);std::copy(saved_u,saved_u+6,prev);
                I=isave;prior=fsave;stop=stopsave;
            }
            for(int k=mode?32:0;k<58;++k){
                int cur=1500+50*k;
                if(!mode && k==32 && both){
                    std::copy(x,x+44,saved);std::copy(prev,prev+6,saved_u);
                    isave=I;fsave=prior;stopsave=stop;
                    std::copy(out,out+28,out+28);
                }
                std::copy(x+12,x+18,info->qpos);
                std::fill(info->qvel,info->qvel+6,0.);
                mj_kinematics(ctrl,info);mj_comPos(ctrl,info);mj_comVel(ctrl,info);
                const double* R=info->xmat+9*link;
                double tip[3],jac[18],g[6],jr,project=0.,den=1.e-8;
                mj_rne(ctrl,info,0,g);
                for(int i=0;i<3;++i){
                    tip[i]=info->xpos[3*link+i];for(int j=0;j<3;++j)tip[i]+=R[3*i+j]*point[j];
                }
                mj_jac(ctrl,info,jac,nullptr,tip,link);
                for(int j=0;j<6;++j){
                    jr=axis[0]*jac[j]+axis[1]*jac[6+j]+axis[2]*jac[12+j];
                    project+=jr*(g[j]-par[24+j]*x[24+j]);den+=jr*jr;
                }
                double f=project/den;
                if(prior>4. && f<.24*prior && wanted[k]>.5*prior)stop=true;
                prior=std::max(0.,f);
                const double target=stop?0.:wanted[k];
                I=stop?0.:std::clamp(I+.23*(target-std::clamp(f,-2.,28.)),-3.,3.);
                double amplitude=std::max(0.,target+I);
                double off[3],inverse[6];
                for(int j=0;j<3;++j)off[j]=center[j]-tip[j];
                damped_inverse(jac,off,inverse);
                const double* at=pose+12*(trial*58+k);
                for(int j=0;j<6;++j){
                    double raw=at[j]-at[6+j]*amplitude+.13*inverse[j];
                    double u=std::clamp(raw,std::max(prev[j]-.036,q0[j]-.32),std::min(prev[j]+.036,q0[j]+.32));
                    for(int a=0;a<50;++a)tape[6*a+j]=prev[j]+(u-prev[j])*std::clamp(1.+a-delay[j],0.,1.);
                    prev[j]=u;
                }
                const double* e=env+(mode*2900+50*k)*16;
                const int rc=dx_step(m,d,50,sub,link,par,q0,a0,g0,point,rest,rotation,tape,e,x,record);
                if(rc)return 2+rc;
                for(int i=0;i<50;++i){
                    int time=cur+i;const double* v=record+92*i;
                    double norm=0.,speed=0.,maxratio=0.;
                    for(int j=0;j<3;++j){double e=v[44+j]-center[j];norm+=e*e;}
                    for(int j=0;j<6;++j){
                        double ratio=v[59+j]*par[24+j]/par[54+j];
                        maxratio=std::max(maxratio,ratio);
                        if(time<3100){
                            row[j]=std::max(row[j],ratio);
                            row[6]=std::max(row[6],std::abs(v[38+j])/par[54+j]);
                        }
                        if(v[12+j]<m->jnt_range[2*j]||v[12+j]>m->jnt_range[2*j+1])row[9]=1.;
                        speed+=v[18+j]*v[18+j];
                    }
                    row[10]=std::max(row[10],maxratio);
                    if(time<3100){
                        row[7]+=v[71];
                        if(maxratio>=.85)row[20]=std::min(row[20],double(time));
                    }
                    if(time>=2580&&time<3100){row[11]+=norm;row[12]+=v[50];}
                    if(time>=3100&&time<3600)row[13]=std::max(row[13],speed);
                    if(time==4399)row[14]=1000.*std::sqrt(norm);
                }
            }
            row[8]=*std::max_element(row,row+6);
            row[11]=1000.*std::sqrt(row[11]/520.);
            row[12]/=520.;row[13]=std::sqrt(row[13]);
            for(int j=0;j<28;++j)if(!std::isfinite(row[j]))return 11;
        }
    }
    return 0;
}
