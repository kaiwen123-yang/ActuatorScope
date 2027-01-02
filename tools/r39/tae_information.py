"""A task direction in the inverse information metric, and its mixed command/parameter derivative."""
from tn_kin import (backend,rate_source,forecast_native,schedule_open,HDIMS,TOL,model_vector,
        np,lru_cache)
from mx_yadirect import bound
from dx_rate import reset,CELLS
from scipy.linalg import eigh
from scipy.optimize import minimize
from tn_solver import controls,optimize,step,geometry
CUT=10
FIRST=16
OBSERVE=24
UPDATE=30
def mixed_source():
    s=rate_source();key="obs[n*12+j]=state[k];"
    assert s.count(key)==1
    return s.replace(key,key+"""
                if constexpr(K==48)if(n>=start && group){
                    double* w=group+(ticks-start)*(5*12*49+50*3*48)+((n-start)*12+j)*48;
                    std::copy(v.x[k],v.x[k]+48,w);
                }""")
driver=lru_cache(None)(bound(backend.__wrapped__,rate_source=mixed_source))
def packets(p,co,cmd,goal,B):
    assert cmd.shape==(48,6) and B.shape==(48,8)and not B[:FIRST].any()
    assert p.shape==(128,)and co.shape==(48,CELLS)
    x,u=[np.copy(a,order="C")for a in reset(p)]
    plan=np.zeros((48,21));plan[:,:6]=cmd;plan[:,13:]=B
    target=goal[500:].copy(order="C")
    tr=np.empty((2400,80));obs=np.empty((48,12));cost=np.empty((3,25));G=np.empty((3,25,48));out=np.empty_like(cmd)
    k=38*(5*12*49+50*3*48)
    buf=np.zeros(k+38*12*48)
    def ptr(y):
        assert y.flags.c_contiguous and y.dtype==np.float64
        return y.ctypes.data
    fn=driver()
    rc=fn(48,ptr(p),ptr(co),ptr(plan),48,CUT,2,3,*map(ptr,(x,u,target,tr,obs,cost,G,buf,out)))
    if rc:raise ArithmeticError(rc)
    jac=buf[k:].reshape(38,12,48)
    assert np.isfinite(jac).all()and not jac[:FIRST-CUT].any()
    return obs[CUT:OBSERVE].copy(),jac[:OBSERVE-CUT].copy()
def design(d,co,fit,mode=2):
    p,m=fit
    z=m["z"]
    # The inverse curvature is local, not a calibrated posterior probability.
    dim=HDIMS[mode]
    limit=np.ones(67);limit[0]=1.51;limit[1:7]=2.8
    keep=np.flatnonzero(limit[:dim]-abs(z[:dim])>.006)
    assert len(keep)>2
    o=forecast_native(p,co,schedule_open(d.cmd),0,job=72,refresh=3)
    h=(o["H"][:OBSERVE,:,keep]/TOL[:,None]).reshape(-1,len(keep))
    scales=np.maximum(.03,np.sqrt((o["Y"][UPDATE-1:-1,18:24]**2).mean(0)))
    F=(o["D"][UPDATE-1:-1,18:24][:,:,keep]/scales[:,None]).reshape(-1,len(keep))
    prior=np.full(67,3.);prior[0]=.7;prior[1:7]=1.
    G=h.T@h+np.diag(prior[keep])
    W=F.T@F/len(F)
    vals,V=eigh(W,G,check_finite=False)
    v=V[:,-1].copy()
    assert abs(v@G@v-1.)<1.e-7
    b=G@v
    free=np.zeros(67);free[keep]=v
    Gpast=np.diag(prior[keep])+h[:CUT*12].T@h[:CUT*12]
    before=float(b@np.linalg.solve(Gpast,b))
    assert before>=1.-1.e-7
    return dict(z=z,p=p,mode=mode,keep=keep,v=free,b=b,W=W,G=G,scale=scales,
                Gpast=Gpast,old=before,task=float(vals[-1]),cost=float(vals.sum()))
def information(d,co,obj,wire):
    o=forecast_native(obj["p"],co[:OBSERVE],schedule_open(wire[:OBSERVE]),0,job=72,refresh=3)
    a=obj["keep"]
    # Identical past and same task target b for every counterfactual action.
    h=(o["H"][CUT:,:,a]/TOL[:,None]).reshape(-1,len(a))
    G=obj["Gpast"]+h.T@h;b=obj["b"]
    x=np.linalg.solve(G,b)
    return np.array([1.-b@x,obj["cost"]-np.trace(np.linalg.solve(G,obj["W"]))])
def gradient(d,co,obj,B,eps=.0015):
    v=obj["v"];eta=eps/max(abs(v).max(),1.e-12)
    params=[model_vector(d.geo,obj["z"]+a*eta*v,obj["mode"],False)for a in (1.,-1.)]
    (yp,A),(ym,C)=[packets(p,co,d.cmd,d.goal,B)for p in params]
    delta=(yp-ym)/(2.*eta*TOL)
    other=(A-C)/(2.*eta*TOL[:,None])
    g=2.*np.einsum("ij,ijk->k",delta,other)
    assert g.shape==(48,)and np.isfinite(g).all()
    return g,params,eta
def propose(d,co,worlds,g,weight=0.,radius=.00150):
    update=weight*g/max(np.linalg.norm(g),1.e-12)
    def solver(f,*args,**kw):
        def cost(v):
            y,q=f(v)
            return y-update@v,q-update
        return minimize(cost,*args,**kw)
    rule=bound(optimize,step=bound(step,minimize=solver))
    return rule(d,co,worlds,radius)
def numerical(d,co,fit,mode=2):
    obj=design(d,co,fit,mode)
    B=controls(FIRST)
    g,params,eta=gradient(d,co,obj,B)
    def pair(u):
        values=[forecast_native(p,co[:OBSERVE],schedule_open(u[:OBSERVE]),0,refresh=3)for p in params]
        x,y=values
        assert all(abs(v["U"]-u[:OBSERVE]).max()<1.e-10 for v in values)
        z=(x["obs"][CUT:]-y["obs"][CUT:])/(2.*eta*TOL)
        return (z*z).sum()
    q=[];f=[];a=[];eps=1.e-6;blocked=0
    for j in range(48):
        v=B@np.eye(48)[j].reshape(8,6)
        if not v[:OBSERVE].any():continue
        x=d.cmd+eps*v;y=d.cmd-eps*v
        if max(abs(np.diff(x,axis=0)).max(),abs(np.diff(y,axis=0)).max())>.025000001:blocked+=1;continue
        q.append((pair(x)-pair(y))/(2.*eps))
        f.append((information(d,co,obj,x)[0]-information(d,co,obj,y)[0])/(2.*eps))
        a.append(g[j])
    a=np.array(a);f=np.array(f);q=np.asarray(q)
    def check(x):
        norm=np.linalg.norm(x)*np.linalg.norm(a)
        return dict(cos=float((x@a)/max(norm,1.e-14)),
           diff=np.quantile(abs(x-a)/(1.+abs(x)+abs(a)),[.5,.95,1.]).tolist(),
           matched=int((x*a>0.).sum()))
    return dict(n=len(a),skipped=blocked,paired=check(q),target=check(f),
        natural=information(d,co,obj,d.cmd).tolist(),gradient=float(np.linalg.norm(g)),
        prior=obj["old"],cost=obj["cost"],top=obj["task"])
