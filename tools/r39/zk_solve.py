"""State-dependent 39 interval pose and tracking optimization after the k=24 measurement."""
from zk_forecast import *
from lh_freedom import all_steps
from dx_hnoise import motion_scales
from dx_replan import positions_for
from of_policy import basis as pose_basis
from mx_qxmenu import common,solve_grid,evaluate_ray,derivatives,worlds
from kv_bank import seal
from jx_episode import latent
from dx_contactctl import joint_contact
from mx_flow import Task,result,dep
from pathlib import Path
SOLVE=PORT+("zk_solve.py","dx_activeqp.cpp","lh_freedom.py")
def nominal(s,m,w,r,i):
    a=controller(s,m,w);env=init_world(s,r,i,2)
    obs=[];cmd=[]
    try:
        for k in range(25):
            y=env.sensed(k)
            if not k:a.start_step(y,s[0]["d"]["m0"],s[3])
            if k<20:a.past_xy.append(a.geom.terms(y[:6])[4][:2].copy())
            u=a.step(k,y)[0];cmd.append(u);obs.append(y)
            if k==19:pkt=seal(a)
            if k<24:env.advance(k,u)
    finally:env.reset_parameters()
    d=state(a,obs,cmd)
    return a,d,pkt
def old(a,pkt,m):
    h=a.infer(m[2])
    W=worlds(pkt,m)
    b=derivatives([W[j]for j in (0,3,6,3*h+1,3*h+2)])
    z,g=evaluate_ray(b,pkt[1],solve_grid(b,pkt[1],"smooth"))
    return z[5:],g
def spline(count=40,width=1.):
    if count==40:return np.pad(np.eye(39),((0,0),(0,1)))
    assert count%8==0
    x=np.linspace(0,38,count)
    v=np.maximum(0.,1.-(abs(np.arange(39)[:,None]-x)/(x[1]-x[0]))/width)
    return v/v.sum(1,keepdims=True)
def derive(v,B,cur=None,extra=False):
    out=[]
    for k in range(0,B.shape[1],8):
        q=sim(v,mv=cur,basis=np.ascontiguousarray(B[:,k:k+8]))
        if k==0:save0=q
        out.append(q)
    G=np.hstack([q["G"]for q in out])
    end=save0["segments"][:,:,0];grad=None
    if extra:grad=np.concatenate([q["segments"][:,:,1:]for q in out],-1)
    return dict(v=v,y=save0["y"],G=G,end=end,grad=grad)
def scale_for(v):
    return motion_scales(dict(y=v["y"]))[:6]
def transform(geo,qr,base,width=3.,null=1.,task=1.,axis=1.,window=None):
    # Project raw trajectory variables into the measured configuration's position tangent spaces.
    s=scale_for(base)
    s=s.max()*(s/s.max())**axis
    N,T,_=pose_basis(geo,qr,s)
    M=np.maximum(0.,1.-abs(np.subtract.outer(np.arange(39),np.arange(39)))/width)
    M/=M.sum(1,keepdims=True)
    if window is not None:M*=window[:,None]
    return np.einsum("tij,tk->tikj",s[:,None]*(N*null+T*task),M).reshape(234,234)
def core(A,b,obj,bias):
    x=np.zeros(240);meta=np.zeros(4);L=A.shape[1];assert L<=240
    a=np.ascontiguousarray(np.pad(A,((0,0),(0,240-L))),dtype="d")
    rhs=np.ascontiguousarray(b,dtype="d");d=np.ascontiguousarray(np.pad(obj,(0,240-L)),dtype="d")
    rc=all_steps()(len(a),a.ctypes.data,rhs.ctypes.data,d.ctypes.data,.16,bias,512,x.ctypes.data,meta.ctypes.data)
    if rc or not np.isfinite(x).all():x.fill(0.)
    return x[:L]
def direction(bundle,past,geo,qr,width=3.,null=1.,task=1.,axis=1.,bias=.3,effort=1.,alt=False,window=None):
    transform0=transform(geo,qr,bundle[0],width,null,task,axis,window)
    mat=[];D=[];goals=[]
    for w in bundle:
        x=w["G"][:,:234]@transform0
        norm=np.linalg.norm(x,axis=1);active=norm>1.e-11
        active[PEAK[w["y"][PEAK]+DRY<past]]=False
        if not active[:4].all():return np.zeros((39,6))
        rows=x[active]/norm[active,None]
        mat.append(rows);goals.append(.12*rows[0]+.88*rows[1])
        power=np.ones(30);power[4:]=effort
        D.append(.16*(1.-power[active]))
        if alt:
            assert w["grad"]is not None
            for k,p in enumerate(PEAK):
                peak=w["end"][:,k];winner=peak.argmax()
                valid=np.flatnonzero((abs(np.arange(len(peak))-winner)>=4)&(peak>.98*max(peak[winner],past[k])))
                if not len(valid):continue
                t=valid[peak[valid].argmax()]
                grad=w["grad"][t,k,:234]@transform0;l=np.linalg.norm(grad)
                if l>1.e-10:
                    mat.append((grad/l)[None]);D.append(np.array([.16+min(.5,(peak[winner]-peak[t])/l)]))
    A=np.concatenate(mat);rhs=np.concatenate(D)
    d=core(A,rhs,np.mean(goals,0),bias)
    u=(transform0@d).reshape(39,6)
    return u/max(1.,abs(u).max()/.00125)
DRY=1.e-7
RATIOS=(3.,2.,1.4,1.,.70,.45,.28,.16,.09,.05,.024,.012)
def screen(bundle,dir,past,ratios=RATIOS):
    best=0.;g=0.;nr=0
    if abs(dir).max()>1.e-11:
        for k in ratios:
            z=dir*k;value=np.inf
            for w in bundle:
                y=sim(w["v"],z)["y"];d=flags(y,w["y"],past)
                if max(d[:2])>=-DRY or d[2:].max()>DRY:break
                value=min(value,-d[1])
            else:
                nr+=1
                if value>g:best=k;g=value
    return best*dir,g,best,nr
def wrap(v):return np.vstack((np.zeros((5,6)),v))
def simulated(s,m,w,r,i,z,rep=0,sub=2,tap=0):
    return episode(s,m,w,r,i,tap,wrap(z),sub,rep)["y"]
def designs(a,d,m,nets):
    p,unc=belief(d,nets);mat=surface(a,d)
    coef=expansion_by_stamp(a.ref,25);h=a.infer(m[2])
    f=lambda shift,rev=None,material=mat:make(a,d,shift,material,rev,coef)
    prior=f(HYPOTHESES[h]);new=f(p[:6]);adj=f(p[:6],p)
    eta=draw_scenarios(39,seed=4089971,count=1)
    sigma=np.minimum(.10,unc[:6])
    return [prior,new,adj,noise(new,eta[1]),noise(new,eta[2]),
        f(p[:6]+sigma),f(p[:6]-sigma),f(p[:6],p,surface(a,d,p))]
