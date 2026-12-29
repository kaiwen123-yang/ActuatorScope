// State-dependent reference-rate envelope. Coefficients are fixed before a fork.
// The four nonlinear features are evaluated on that branch's own rotor speed and setpoint error.
struct Envelope{
    double value,de,dv,dg[4];
};
inline Envelope envelope(double e,double v,const double* code){
    const double dir=std::tanh(e*300.);
    const double ddir=300.*(1.-dir*dir);
    const double f=std::tanh(v*9.);
    const double g=std::tanh(v*2.5);
    const double df=9.*(1.-f*f),dg=2.5*(1.-g*g);
    const double x=dir*(code[0]*f+code[1]*g)+code[2]*g*g+code[3]*f;
    const double h=std::tanh(x/.55),jac=1.-h*h;
    return {1.+.55*h,jac*ddir*(code[0]*f+code[1]*g),
            jac*(dir*(code[0]*df+code[1]*dg)+2.*code[2]*g*dg+code[3]*df),
            {jac*dir*f,jac*dir*g,jac*g*g,jac*f}};
}
