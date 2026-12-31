"""Physical derivative with respect to the transmitted wire and the native clipping response.
Preserve forward dynamics and all delayed wire values. Detach only the feedback at the *output* of the limiter."""
from wt_center import (original,sim,controls,derive,spline,full,project,retarget,controller_source,
                       FunctionType,lru_cache,matrix,np)
def wire_source(cw):
    s=controller_source(cw)
    a=s.index("if(u[j]!=clip1)setzero(v.u[j],K);")
    b=s.index("\n            }\n            if(n+1<44)",a)
    assert "std::copy(transmitted[j]"in s[a:b]and s[a:b].count("basis[n*8+h]")==1
    return s[:a]+"""setzero(v.u[j],K);
                for(int h=0;h<8;++h)v.u[j][6*h+j]=basis[n*8+h];"""+s[b:]
@lru_cache(None)
def wire():
    create=original.__wrapped__
    make=FunctionType(create.__code__,dict(create.__globals__,controller_source=wire_source))
    fn=make()
    return FunctionType(sim.__code__,dict(sim.__globals__,kernel=lambda:fn),argdefs=sim.__defaults__)
def anchor(w,goal,original=False):
    if original:return w,0.
    q,err=retarget(w,goal)
    # Preserve predicted excess before clipping, not only the value after projection.
    projected=project(w,goal)
    q["plan"][1:,:6]+=goal[1:]-projected[1:]
    diff=abs(controls(sim(q,log=True))-projected).max()
    assert diff<1.e-7
    return q,max(err,diff)
def factors(w,x,goal,original=False):
    aligned,err=anchor(w,goal,original)
    base=project(w,goal)
    # Analytic J_u includes native feedback and rate/position limits.
    from zv_fast import BASIS
    obs=[sim(aligned,basis=t,log=True)for t in BASIS]
    F=obs[0];Y=F["y"]
    J=np.hstack([q["G"]for q in obs])[:,:60]
    g=full(x["h"],x["past"],Y,J)[1]
    wire_jac=np.concatenate([r["jac"][::50,15:21]for r in obs],-1).reshape(234,-1)[:,:60]
    err=max(err,abs(controls(F)-base).max())
    ext=FunctionType(derive.__code__,dict(derive.__globals__,sim=wire()),argdefs=derive.__defaults__)
    out=ext(aligned,spline())
    d=full(x["h"],x["past"],out["y"],out["G"])[1]
    diff=float(abs(Y-out["y"]).max())
    chain=float(abs(g-d@wire_jac).max())
    assert max(err,diff)<1.e-7 and chain<1.e-6,(err,diff,chain)
    return g,d,wire_jac,err,diff,chain
