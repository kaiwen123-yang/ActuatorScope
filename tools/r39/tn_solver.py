"""Whole-trajectory control in a continuous coefficient space, with nonlinear action checks."""
import numpy as np
from tn_kin import tangent,simulate,controls
from scipy.optimize import linprog,minimize,OptimizeWarning
import warnings
EPS=1.e-7
def positions(d,z,derivative=False):
    # 500 ms to episode end. All target positions are known before the episode.
    tr=z["tr"]
    delta=(tr[500:,60:63]-d.goal[500:])*1000.
    first=d.span
    second=900+d.span
    axis=d.goal[first+500]-d.goal[0];axis/=np.linalg.norm(axis)
    n=len(delta)
    a=(delta[first:900]@axis)
    b=-(delta[second:]@axis)
    j=int(a.argmax());k=int(b.argmax())
    at,sign=(first+j,1.) if a[j]>b[k]else(second+k,-1.)
    peak=max(float(a[j]),float(b[k]),0.)
    err=[];G=[]
    for q in (slice(None),slice(first,900),slice(second,None),slice(-1,None)):
        e=delta[q]
        y=np.sqrt((e*e).sum()/len(e))
        err.append(y)
        if derivative:G.append(np.einsum("td,tdj->j",e,z["tcp"][q])*1000./(len(e)*max(y,1.e-12)))
    values=np.r_[err,peak,z["score"][2,1:13],np.max(tr[:,48:60],0)]
    assert abs(z["score"][-1,0]-err[0])<1.e-7
    if not derivative:return values
    G.append(sign*1000.*(axis@z["tcp"][at])if peak>0 else np.zeros(48))
    peak_j=z["J"][2,13:].copy()
    held=np.max(tr[:500,48:60],0)
    peak_j[held>=z["score"][2,13:]]=0.
    return values,np.vstack((np.stack(G),z["J"][2,1:13],peak_j))
def geometry(d,par,co,start=24,grid=None):
    B=controls(start)if grid is None else grid
    v=tangent(par,co,d.cmd,d.goal,B)
    y,J=positions(d,v,True)
    trig=v["region"][:,:,0]
    assert np.max(trig-y[17:])<1.e-8
    return dict(y=y,J=J,tops=trig,peaks=v["region"][:,:,1:],B=B,par=par,wire=v["U"])
def limit_rows(cmd,q0,B,radius):
    # Clip-free linearized displacement and slew constraints in the same nominal coordinates.
    M=np.kron(B,np.eye(6))
    dk=np.diff(M.reshape(-1,6,48),axis=0).reshape(-1,48)
    p=(cmd-q0).ravel()
    v=np.diff(cmd,axis=0).ravel()
    H=np.vstack([M,-M,dk,-dk])
    b=np.r_[.12-p,.12+p,.025-v,.025+v]
    assert b.min()>-2.e-12
    keep=(abs(H).sum(1)>1.e-10)&(b<=radius*abs(H).sum(1)+1.e-12)
    return H[keep],np.maximum(0.,b[keep])/radius
def constraints(g,radius,robust=False):
    J=g["J"];norm=np.linalg.norm(J,axis=1)
    A=J/np.maximum(norm[:,None],1.e-9)
    keep=norm>1.e-7
    # A strict tracking improvement, reserve for each movable constraint.
    price=np.r_[1.,.18,.65,.25,.22,np.full(12,.48),np.full(12,.27)]
    a=A[keep];r=price[keep];b=np.zeros(len(a))
    if robust:
        V=g["peaks"];dist=g["y"][17:]-g["tops"]
        L=np.linalg.norm(V,axis=-1)
        valid=(L>1.e-7)&(dist>1.e-9)&(dist<.84*radius*L)
        a=np.vstack((a,V[valid]/L[valid,None]));r=np.r_[r,np.full(valid.sum(),.12)]
        b=np.r_[b,dist[valid]/(L[valid]*radius)]
    return a,b,r,A
def step(d,stack,radius=.0015,robust=True,track=.45):
    e=[constraints(w,radius,robust)for w in stack]
    A,b,r=[np.concatenate([u[j]for u in e])for j in range(3)]
    L,U=limit_rows(d.cmd,d.q,stack[0]["B"],radius)
    allc=np.column_stack((np.vstack((A,L)),np.r_[r,np.zeros(len(L))]))
    bd=np.r_[b,U]
    obj=np.r_[np.zeros(48),-1.]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore",OptimizeWarning)
        ans=linprog(obj,allc,bd,bounds=[(-1.,1.)]*48+[(0.,2.)],method="highs",
             options={"threads":1,"primal_feasibility_tolerance":1.e-8,"dual_feasibility_tolerance":1.e-8})
    if not ans.success or ans.x[-1]<1.e-6:return np.zeros(48),0.,0
    lb=ans.x[-1]*.56;A=allc[:,:48];b=bd-lb*allc[:,48]
    goal=np.mean([x[3][0]*.6+x[3][2]*.4 for x in e],axis=0)
    D=np.diff(np.eye(48).reshape(8,6,48),axis=0).reshape(-1,48)
    Q=np.eye(48)+.6*D.T@D
    # Smooth minimum-norm interior correction; fallback still undergoes the same nonlinear test.
    def f(u):return .5*u@Q@u+track*goal@u,Q@u+track*goal
    res=minimize(f,ans.x[:-1],method="SLSQP",jac=True,bounds=[(-1.,1.)]*48,
       constraints=dict(type="ineq",fun=lambda u:b-A@u,jac=lambda u:-A),
       options=dict(maxiter=70,ftol=1.e-9))
    good=res.success and (A@res.x-b).max()<1.e-7
    z=res.x if good else ans.x[:-1]
    assert (A@z-b).max()<1.e-6
    return z*radius,ans.x[-1],1 if good else 2
def verify(d,co,w,u):
    ans=simulate(w["par"],co,u,d.goal)
    return positions(d,ans)-w["y"],float(abs(ans["U"]-u).max())
def optimize(d,co,stack,radius=.0015,robust=True,track=.45):
    z,margin,solved=step(d,stack,radius,robust,track);B=stack[0]["B"]
    best=np.zeros_like(d.cmd);scale=0.;calls=0;gain=0.;max_clip=0.
    if solved:
        delta=B@z.reshape(8,6)
        for c in (1.,.60,.30,.15,.075,.035,.015):
            u=d.cmd+c*delta
            trial=[]
            for w in stack:
                diff,clip=verify(d,co,w,u);calls+=1
                max_clip=max(max_clip,clip)
                if clip>1.e-9 or diff[0]>=-EPS or (diff[1:]>EPS).any():break
                trial.append(-diff[0])
            if len(trial)==len(stack):
                best=c*delta;scale=c;gain=min(trial);break
    assert abs(best).max()<=radius+1.e-10
    return best,np.array([margin,solved,scale,calls,gain,max_clip,abs(best).max()])
def verify_gradient(d,co,p,start=24,r=1.e-7):
    g=geometry(d,p,co,start);B=g["B"]
    rng=np.random.default_rng(87101);records=[];skips=0
    for j in range(48):
        a=B@np.eye(48)[j].reshape(8,6)
        v=d.cmd+r*a;w=d.cmd-r*a
        u,c=verify(d,co,g,v);t,b=verify(d,co,g,w)
        if max(c,b)>1.e-11:skips+=1;continue
        h=(u-t)/(2*r);q=g["J"][:,j]
        diff=abs(h-q)/(1.+abs(h)+abs(q))
        records.append(diff)
    a=np.array(records)
    return len(a),skips,(np.percentile(a,[50,95,100])if len(a)else np.zeros(3))
