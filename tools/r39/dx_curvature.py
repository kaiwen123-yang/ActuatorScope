"""Offline control opportunity diagnostics under privileged dynamics.
Reconstruct quadratic RMS constraints from per-sample sensitivities. Retain peak competitors.
"""
from dx_pressure import *
from scipy.optimize import minimize
QUADFILES=PRESSFILES+("dx_curvature.py",)
BAND=.001
KINDS_Q=("basic","weighted","minnorm","curved","reserve")
RATES_Q=(1.,.5,.25,.125,.0625,.03125,.015625,.0078125,.00390625,.001953125)

def roll_fd(pkt,world,state,env,noiseq=None,step=1.e-6):
    ref=pkt["ref"];r=ref["request"][1000:]
    def packet(act):
        y=continue_pressure(pkt,world,state,env,act,noiseq)[0]
        contact=y[:,50]-r[:,3]
        value=np.column_stack((contact,1000.*(y[:,44:46]-r[:,:2]),y[:,24:30],y[:,32:38]))
        peaks=np.column_stack((y[:,57],y[:,59:71],y[:,50]))
        return outcome(y,ref),value,peaks
    base,obs,maxima=packet(QBASE)
    dx=[];terms=[];slope=[]
    for b in DIRECTIONS:
        p=packet(step*b);n=packet(-step*b)
        dx.append((p[0]-n[0])/(2.*step))
        terms.append((p[1]-n[1])*(BAND/(2.*step)))
        slope.append((p[2]-n[2])*(BAND/(2.*step)))
    return dict(y=base,q=obs,J=np.ascontiguousarray(np.stack(terms,2)),peak=maxima,
                particle=np.ascontiguousarray(np.stack(slope,2)),direction=np.stack(dx,1)[:30],
                run=lambda a:packet(a)[0])

def convex_rows(fd):
    J=fd["J"];v=fd["q"]
    # 4 task RMS constraints (whole future, entire sweep) plus 12 burden RMS.
    sets=[(0,1,len(v)),(0,1,HOLD*50),(1,3,len(v)),(1,3,HOLD*50)]
    sets.extend([(j,j+1,len(v))for j in range(3,15)])
    lin=[];grams=[]
    for a,b,n in sets:
        H=J[:n,a:b].reshape(-1,48);f=v[:n,a:b].flatten()
        g=2.*(H.T@f)
        Q=H.T@H
        h=max(1.e-13,np.linalg.norm(g),.04*np.trace(Q))
        lin.append(g/h);grams.append(Q/h)
    G=np.array(lin);Q=np.stack(grams)
    # Exact-in-the-linearization near-peak rows. A row unable to bind in the box can be pruned.
    amplitude=fd["peak"]
    bounds=np.r_[amplitude[:,:13].max(0),amplitude[-300:,13].max()]
    offset=bounds-amplitude
    offset[:-300,13]=1.e4
    grad=fd["particle"]
    norm=np.linalg.norm(grad,axis=2)
    take=(norm>1.e-12)&(np.sum(abs(grad),axis=2)>=offset-1.e-11)
    peaks=grad[take]/norm[take,None]
    b=offset[take]/norm[take]
    membership=np.where(take)[1]
    return G,Q,peaks,b,membership

def quadratic_guess(data,rho=.0,rounds=8):
    G,Q,A,b,groups=data
    # Maximize common normalized descent of both task errors. Lazily append violated peak constraints.
    pins=set()
    for j in range(14):
        idx=np.where(groups==j)[0]
        if len(idx):
            pins.add(int(idx[b[idx].argmin()]))
    best=np.zeros(49)
    weights=np.r_[1.,1.,np.ones(14)*rho]
    def objective(x):return -x[-1]+.0001*(x[:-1]@x[:-1])
    def grad(x):return np.r_[.0002*x[:-1],-1.]
    def calc(x):
        return -(G@x[:-1]+((Q@x[:-1])*x[:-1]).sum(1)+weights*x[-1])
    def jac(x):return -np.column_stack((G+2.*(Q@x[:-1]),weights))
    last=best.copy();success=False;nfev=0
    for _ in range(rounds):
        sel=np.array(sorted(pins),dtype=int)
        face=np.column_stack([A[sel],np.full(len(sel),rho)])
        rhs=b[sel]
        res=minimize(objective,last,jac=grad,method="SLSQP",bounds=[(-1.,1.)]*48+[(0.,2.)],
                constraints=[dict(type="ineq",fun=calc,jac=jac),
                       dict(type="ineq",fun=lambda x:rhs-face@x,jac=lambda x:-face)],
                options=dict(maxiter=110,ftol=1.e-8))
        nfev+=res.nfev
        last=res.x
        violation=A@last[:-1]+rho*last[-1]-b
        if violation.max(initial=0.)<1.e-6 and calc(last).min()>-1.e-6:
            best=last;success=bool(res.success);break
        for j in range(14):
            idx=np.flatnonzero(groups==j)
            if len(idx):
                keep=idx[violation[idx]>1.e-6]
                if len(keep)>4:keep=keep[np.argpartition(violation[keep],-4)[-4:]]
                pins.update(int(v)for v in keep)
    # Validate all retained peak rows even if a convergence flag was pessimistic.
    if np.max(A@best[:-1]+rho*best[-1]-b,initial=0.)>1.e-6:raise AssertionError("peak feasibility")
    return best[:-1],dict(margin=float(best[-1]),success=bool(success),cuts=len(pins),evaluations=int(nfev))

def probe_vectors(fd):
    g=fd["direction"]
    b=pressure_inequalities(g)
    full,margin=direction_bank(b)
    # Axis weights derived from the predicted RMS shaft load, including the unladen first axis.
    amp=np.clip(fd["y"][12:18]/plant.KP/.025,.008,1.)
    u=np.tile(amp,8)
    weighted,_=direction_bank(pressure_inequalities(g*u[None]))
    # Curvature-weighted minimum-energy direction under a local pressure target.
    data=convex_rows(fd)
    G,Q,peaks,h,idx=data
    C=.04*np.eye(48)+Q.sum(0)
    v,U=np.linalg.eigh(C)
    W=(U/np.sqrt(v)[None,:])@U.T
    minrow,_=direction_bank(pressure_inequalities(g@W))
    minvec=[(W@a)/max(1.e-9,float(np.max(abs(W@a))))for a in minrow]
    curved,cstat=quadratic_guess(data,0.)
    reserve,rstat=quadratic_guess(data,.045)
    return dict(basic=full,weighted=[a*u for a in weighted],minnorm=minvec,curved=[curved],reserve=[reserve]),(margin,cstat,rstat)

def pick_fd(fd,vecs):
    best=QBASE.copy()
    val=0.;count=0
    for a in vecs:
        if max(abs(a))<=1.e-8:continue
        direction=CURVES@a.reshape(8,6)
        for scale in RATES_Q:
            v=direction*BAND*scale
            y=fd["run"](v);count+=1
            if qualifies(y,fd["y"]):
                gain=float((fd["y"][:2]-y[:2]).min())
                if gain>val:best=v;val=gain
                break
    return best,val,count

def study_quad(seed,i,family,material,known_noise=False):
    tr=trial(seed,i,family,material)
    z,j=calibrate(tr)
    p,s,early=prefix_hold(tr,z,j)
    noiseq=tr["noise"][EDIT:LC]if known_noise else None
    fd=roll_fd(p,tr["sim"],s,tr["real"][EDIT*50:MSEC],noiseq)
    vectors,checks=probe_vectors(fd)
    answers=[pick_fd(fd,vectors[k])for k in KINDS_Q]
    acts=[QBASE]+[v[0]for v in answers]
    stats=pack([dict(gain=g,queries=n)for v,g,n in answers])
    y=np.stack([lower(tr,p,s,early,acts,sub)for sub in (2,4)])
    return y,stats,np.stack(acts),checks
