// P28 history-only proposal audit. The virtual test signal is common to every history.
#include "p26_joint.cpp"
extern "C" void test28(int n,int m,const double* rx,const double* parms,double* errors,double* shape) {
  for(int i=0;i<n;i++) for(int j=0;j<m;j++){
    p26::P p;int k=i*m+j;
    std::copy_n(parms+16*k,16,p.data());
    p26::cost(rx+i*240*8,p,errors+k*5);
    // Synthetic reference pulses in internal command space only. Not candidate plans.
    double r=0.,x=0.,v=0.;
    for(int t=0;t<100;t++){
      int u=t-int(p[7]);
      double c=(u<0 ? 0. : u<14 ? .006*u : u<28 ? .084 : u<38 ? .084-.018*(u-28) :
                u<60 ? -.096 : u<68 ? -.096+.012*(u-60) : 0.);
      r+=p[10]*(c-r);
      double goal=std::clamp(1000.*(r-x),-p[11],p[11]);
      v+=std::clamp(goal-v,-.001*p[12],.001*p[12]);
      x+=.001*v;
      if(t%4==3)shape[k*25+t/4]=1000.*x;
    }
  }
}
