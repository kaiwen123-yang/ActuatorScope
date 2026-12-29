// Per-axis alternative transition. The estimator knows an approximate smooth family.
// hard=true is reserved for a separately labelled stronger physics-library ablation.
struct Shaper{
    double rate,drift,hz,limit,dead,skew;
};
inline Shaper shape_law(double e,double k,double limit,double dead,double asym,double hard){
    if(limit<=0.)return {k*e,k,e,0.,0.,0.};
    double r,ds,dr,dd,dv,dl,du,da;
    if(hard>0.){
        r=sign(e)*std::max(0.,abs(e)-dead);
        dr=abs(e)>dead?1.:0.;dd=-sign(e)*dr;
        const double v=k*r;
        const double y=std::clamp(v,-limit,limit);
        dv=abs(v)<limit?1.:0.;dl=(1.-dv)*sign(v);
        const double w=std::tanh(5.*y);
        ds=y*(1.+asym*w);
        du=1.+asym*(w+5.*y*(1.-w*w));da=y*w;
    }else{
        const double c=.00025;
        const double a=e+dead,b=e-dead;
        const double ap=std::sqrt(a*a+c*c),bp=std::sqrt(b*b+c*c);
        r=e-.5*(ap-bp);dr=1.-.5*(a/ap-b/bp);dd=-.5*(a/ap+b/bp);
        const double v=k*r;
        const double x=v+limit,y=v-limit;
        const double f=.13;
        const double xp=std::sqrt(x*x+f*f),yp=std::sqrt(y*y+f*f);
        const double u=.5*(xp-yp);
        dv=.5*(x/xp-y/yp);dl=.5*(x/xp+y/yp);
        const double d=std::sqrt(u*u+.047);
        const double w=u/d;
        ds=u*(1.+asym*w);
        du=1.+asym*w*(2.-w*w);da=u*w;
    }
    return {ds,du*dv*k*dr,du*dv*r,du*dl,du*dv*k*dd,da};
}
