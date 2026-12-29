// Multiple command forks of the identified six-axis plant. Inputs are frozen before entry.
// Each branch owns its current, rotor, queue, contact hypothesis and integral accumulator.
// A separate mjData is supplied to each CPU worker; the mjModel is immutable during the call.
extern "C" int feedback_bank(const mjModel* m,mjData* d,int link,int sub,int count,int first,
     const double* par,const double* q0,const double* a0,const double* g0,const double* point,
     const double* rest,const double* rotation,const double* x0,const double* last,
     const double* env,const double* target,const double* plan,const double* gain,
     const double* mapping,const double* delays,const double* actions,double I0,double* result){
    if(m->nv!=6||m->nq!=6||sub<1||count<=0||first<0||first+4>64||link<=0||link>=m->nbody)return -1;
    double x[44],v[50*92],u[50*6];
    for(int branch=0;branch<count;++branch){
        double prev[6],I=I0;
        std::copy(x0,x0+44,x);
        std::copy(last,last+6,prev);
        double* row=result+29*branch;
        std::fill(row,row+29,0.);
        for(int k=0;k<4;++k){
            // Same gravity-only controller as in branch generation. Never read an actual future sensor.
            std::copy(x+12,x+18,d->qpos);std::fill(d->qvel,d->qvel+6,0.);
            mj_kinematics(m,d);mj_comPos(m,d);mj_comVel(m,d);
            double bias[6],tip[3],jac[18];
            mj_rne(m,d,0,bias);
            const double* R=d->xmat+9*link;
            for(int i=0;i<3;++i){
                tip[i]=d->xpos[3*link+i];
                for(int l=0;l<3;++l)tip[i]+=R[3*i+l]*point[l];
            }
            mj_jac(m,d,jac,nullptr,tip,link);
            double val=0.,den=1.e-8;
            for(int i=0;i<6;++i){
                val+=jac[12+i]*(bias[i]-par[24+i]*x[24+i]);den+=jac[12+i]*jac[12+i];
            }
            double estimated=val/den;
            const double* goal=target+4*50*k;
            if(first+k>=10 && first+k<54){
                I=std::clamp(.992*I+std::clamp(.28*(estimated-goal[3]),-.38,.38),-2.8,2.8);
            }else I*=.72;
            for(int i=0;i<6;++i){
                double tangential=mapping[2*i]*(goal[0]-tip[0])+mapping[2*i+1]*(goal[1]-tip[1]);
                const double raw=plan[6*k+i]+gain[6*k+i]*(I+actions[2*branch])+(.20+actions[2*branch+1])*tangential;
                const double next=std::clamp(raw,std::max(prev[i]-.025,q0[i]-.12),std::min(prev[i]+.025,q0[i]+.12));
                for(int h=0;h<50;++h){
                    double wt=std::clamp(1.+double(h)-delays[i],0.,1.);
                    u[6*h+i]=prev[i]+wt*(next-prev[i]);
                }
                prev[i]=next;
            }
            int rc=dx_step(m,d,50,sub,link,par,q0,a0,g0,point,rest,rotation,u,env+16*50*k,x,v);
            if(rc)return rc;
            for(int h=0;h<50;++h){
                const double* s=v+92*h;
                const double* aim=goal+4*h;
                double e=s[50]-aim[3],dx=s[44]-aim[0],dy=s[45]-aim[1];
                row[0]+=e*e;row[1]+=dx*dx+dy*dy;row[2]=std::max(row[2],s[57]);
                row[3]+=s[50];row[4]+=double(s[50]<.1);
                for(int i=0;i<6;++i){
                    row[5+i]+=s[24+i]*s[24+i];
                    row[11+i]+=s[32+i]*s[32+i];
                    row[17+i]=std::max(row[17+i],s[59+i]);
                    row[23+i]=std::max(row[23+i],s[65+i]);
                }
            }
        }
        row[0]=std::sqrt(row[0]/200.);row[1]=std::sqrt(row[1]/200.)*1000.;
        row[3]/=200.;row[4]/=200.;
        for(int j=5;j<17;++j)row[j]=std::sqrt(row[j]/200.);
        for(int j=0;j<29;++j)if(!std::isfinite(row[j]))return 6;
    }
    return 0;
}
