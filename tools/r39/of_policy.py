"""Time-aligned policy intervention in virtual dynamics and in the independent simulation scorer."""
from nr_actions import *
from mx_core import Geometry,SRC
from dx_surrogate import controller_source
from functools import lru_cache
import subprocess as sp,ctypes as ct,hashlib,fcntl
from dx_directional import FD_RATIOS
CTRL_FILES_OF=FILES+("dx_activeqp.cpp","dx_contact_step.cpp","dx_horizon.py","dx_surrogate.py",
                "dx_phase.py","mx_core.py","of_policy.py",DIR/"jxcal2/fuse/done.json")
BASE=np.array([.46,.60])
UNIT=np.array([.06,.12])
@lru_cache(None)
def loop():
    # Kernel n=0 is k=20. The packet at k=24 controls k=25.
    coef=np.load(verify(DIR/"jxcal2/fuse")/"params.npz")["effects"]
    s=controller_source(tuple(coef))
    for field,val in (("igain",".46"),("feedback",".60")):
        old="law."+field;assert s.count(old)==2
        s=s.replace(old,"(n>=4?"+old+":"+val+")")
    flags=["-O3","-march=native","-mprefer-vector-width=512","-fno-math-errno","-fno-trapping-math",
           "-ffp-contract=fast","-std=c++17","-Werror","-Wall","-Wextra","-fPIC","-shared"]
    root=DIR.parent/"kernel";root.mkdir(exist_ok=True,parents=True)
    dest=root/("of_"+hashlib.sha256((s+str(flags)).encode()).hexdigest()[:22]+".so")
    with (root/"build.lock").open("a")as fp:
        fcntl.flock(fp,fcntl.LOCK_EX)
        if not dest.exists():
            tmp=dest.with_suffix(".tmp"+str(os.getpid()))
            sp.run(["g++",*flags,"-x","c++","-","-o",str(tmp)],input=s,text=True,check=True)
            tmp.replace(dest)
    fn=ct.CDLL(str(dest)).touchsolve
    fn.argtypes=[ct.c_void_p]*9+[ct.c_double,ct.c_int,ct.c_int]+[ct.c_void_p]*4
    fn.restype=ct.c_int
    return fn
def adjusted(w,fb):
    p,m,c,*rest=w["inputs"]
    np.testing.assert_allclose(c[:2],BASE,rtol=0.,atol=1.e-14)
    t=c.copy();t[:2]+=fb
    return dict(w,inputs=(p,m,t,*rest),fn=loop())
def replay(w,move,fb,trace=False):
    return replay_horizon(adjusted(w,fb)if fb.any()else w,move,trace=trace)
def slopes(info,eps=1.e-4):
    ans=[]
    for q in info:
        mat=[]
        for e in np.eye(2)*eps:
            z=[replay(q["estimate"],None,sg*e)["y"]for sg in (1.,-1.)]
            mat.append((z[0][:30]-z[1][:30])/(2.*eps))
        ans.append(dict(q,feedback=np.stack(mat,1)))
    return ans
def scene(s,m,w,root,i):
    # Reconstruct the nominal reference solely from the allowed initial readout.
    agent=controller(s,m,w,geometry=False);env=init_world(s,root,i,2)
    try:agent.start_step(env.sensed(0),s[0]["d"]["m0"],s[3])
    finally:env.reset_parameters()
    return agent.geom,agent.ref["qr"][25:].copy()
def intervene(a,move,fb):
    p=a.ctrl.pi
    assert p.step==24 and not move[:5].any()
    assert abs(p.ki-BASE[0])<1.e-12 and abs(p.lateral-BASE[1])<1.e-12
    assert abs(fb).max()<=.25 and abs(move).max()<=.005001
    p.ki,p.lateral=map(float,BASE+fb)
    p.preview[24:63]+=move[5:]
def execute(s,m,w,root,i,move,fb,repeat=0,sub=2):
    agent=controller(s,m,w,geometry=False);env=init_world(s,root,i,sub,repeat)
    flags=[];cmd=[];sig=[];v=[];est=[]
    try:
        for k in range(64):
            y=env.sensed(k)
            if not k:agent.start_step(y,s[0]["d"]["m0"],s[3])
            if k==24:intervene(agent,move,fb)
            u,f,z,flag=agent.step(k,y)
            flags.append(flag);cmd.append(u);sig.append(z);est.append(f)
            v.append(env.advance(k,u))
    finally:env.reset_parameters()
    v=np.vstack(v);cmd=np.stack(cmd)
    assert abs(np.diff(cmd,axis=0)).max()<.02500001 and abs(cmd-agent.ref["q"]).max()<.12000001
    out=evaluate_contact(agent.ref,(v,np.array(sig),np.r_[False,flags[:-1]],np.zeros(64),cmd))
    return dict(wave=v[:,np.r_[24:30,32:38]],peak=v[:,59:71],cmd=cmd,
                proof=agent.evidence(),scores=np.r_[out,rms(np.array(est)-v[::50,50])])
def basis(geo,qr,scale):
    # P maps a scaled command into the Cartesian-position null space of the nominal arm.
    jac=np.stack([geo.terms(q)[3]for q in qr])
    j=jac*scale
    pinv=np.linalg.pinv(j,rcond=1.e-9)
    task=pinv@j
    null=np.eye(6)[None]-task
    err=abs(j@null).max()
    assert err<1.e-11 and abs(np.trace(null,axis1=1,axis2=2)-3.).max()<1.e-6
    return null,task,float(err)
def shape_matrix(width):
    z=np.arange(39)
    v=np.maximum(0.,1.-abs(z[:,None]-z[None,:])/width)
    return v/v.sum(1,keepdims=True)
def direction(info,pref,proj,scale,mode,width=3.,bias=1.,bal=1.):
    null,task,_=proj;M=shape_matrix(width)
    geom=scale[:,None]*null*(0. if mode=="no_pose"else bal)
    ref=scale[:,None]*task*(0. if mode=="no_path"else 1.)
    law=UNIT*(0. if mode=="no_feedback"else 1.)
    rows=[];targets=[]
    for q in info:
        g=q["G"][:,6:].reshape(30,39,6)
        j=np.einsum("ntj,tjk->ntk",g,geom+ref)
        r=np.zeros((30,240));r[:,:234]=np.einsum("ntj,tk->nkj",j,M).reshape(30,-1)
        r[:,234:236]=q["feedback"]*law
        length=np.linalg.norm(r,axis=1)
        use=length>1.e-10;use[PEAK[q["output"][PEAK]+DRY<pref[1]]]=False
        assert use[:4].all()
        y=r[use]/length[use,None]
        rows.append(y);targets.append(.1*y[0]+.9*y[1])
    A=np.ascontiguousarray(np.vstack(rows));cost=np.ascontiguousarray(np.mean(targets,0))
    rhs=np.zeros(len(A));x=np.zeros(240);meta=np.zeros(4)
    rc=all_steps()(len(A),A.ctypes.data,rhs.ctypes.data,cost.ctypes.data,.16,bias,384,x.ctypes.data,meta.ctypes.data)
    if rc or np.max(A@x)>=0.:x.fill(0.)
    path=M@x[:234].reshape(39,6)
    p=np.einsum("tjk,tk->tj",geom,path);t=np.einsum("tjk,tk->tj",ref,path);f=law*x[234:236]
    factor=max(1.,abs(p+t).max()/.00125,abs(f/UNIT).max())
    return p/factor,t/factor,f/factor
def search(info,pref,ray,ratios=FD_RATIOS):
    p,t,f=ray
    move=np.zeros((44,6));move[5:]=p+t
    best=alpha=0.
    if max(abs(move).max(),abs(f).max())>1.e-10:
        for ratio in ratios:
            worst=np.inf
            for q in info:
                y=extend(replay(q["estimate"],move*ratio,f*ratio)["y"],pref)
                old=extend(q["output"],pref)
                if not qualifies(y,old):break
                worst=min(worst,float(old[1]-y[1]))
            else:
                if worst>best:alpha=ratio;best=worst
    return move*alpha,f*alpha,best,np.array([abs(p).max(),abs(t).max(),abs(f).max()])*alpha
