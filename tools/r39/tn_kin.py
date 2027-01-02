"""Extension of the existing DX tangent. Only observes real packets up to the control cut."""
from dx_rate import (rate_source,ratefn,library_fast,ROOT,forecast_native,model_vector,prepare,schedule_open,
             HDIMS,TOL,Geometry,np,ct,hashlib,os,fcntl,sp,lru_cache)
from mx_policy import Brake
from tl_plant import Causal,plant,law,NOISE,system,noise,material,task_axis,step_command,np,ZERO
from tm_program import score
from mx_tlfit import seed
import torch
from types import SimpleNamespace
@lru_cache(None)
def backend():
    text=rate_source()
    locate="if constexpr(K==48)if(n>=start)v.store(r,z,err,a,s,index,vx,!mid&&!b);"
    assert text.count(locate)==1
    text=text.replace(locate,locate+"""
                        if constexpr(K==48)if(n>=start && group && !mid && !b){
                            double* tcp=group+(ticks-start)*5*12*49+(ms-start*50)*3*48;
                            for(int i=0;i<3;++i)for(int l=0;l<48;++l){
                                double der=0.;
                                for(int j=0;j<6;++j)der+=r.J[i][j]*vx[12+j][l];
                                tcp[i*48+l]=der;
                            }
                        }""")
    flags=["-O3","-march=native","-mprefer-vector-width=512","-fno-math-errno","-fno-trapping-math",
           "-ffp-contract=fast","-std=c++17","-Werror","-Wall","-Wextra","-shared","-fPIC"]
    folder=ROOT/"kernel";folder.mkdir(exist_ok=True,parents=True)
    path=folder/("tn"+hashlib.sha256((text+str(flags)).encode()).hexdigest()[:24]+".so")
    with (folder/"build.lock").open("a")as f:
        fcntl.flock(f,fcntl.LOCK_EX)
        if not path.exists():
            tmp=path.with_suffix(".pending"+str(os.getpid()))
            sp.run(["g++",*flags,"-x","c++","-","-o",str(tmp)],input=text,text=True,check=True)
            tmp.replace(path)
    fn=ct.CDLL(str(path)).bundle;fn.argtypes=library_fast().argtypes;fn.restype=ct.c_int
    return fn
def tangent(p,co,cmd,goal,basis,refresh=3):
    n=len(cmd);offset=10;b=n-offset
    assert n==48 and basis.shape==(48,8)and not basis[:offset].any()
    from dx_rate import reset,CELLS
    x,u=[z.copy(order="C")for z in reset(p)]
    plan=np.zeros((n,21));plan[:,:6]=cmd;plan[:,13:]=basis
    xyz=goal[500:].copy(order="C");tr=np.empty((n*50,80));cost=np.empty((3,25))
    assert p.shape==(128,)and co.shape==(n,CELLS)and xyz.shape==(50*b,3)
    obs=np.empty((n,12));J=np.empty((3,25,48));out=np.empty_like(cmd)
    block=np.zeros(b*5*12*49+b*50*3*48)
    def ptr(a):
        assert a.flags.c_contiguous and a.dtype==np.float64
        return a.ctypes.data
    rc=backend()(48,ptr(p),ptr(co),ptr(plan),n,offset,2,refresh,
                 *map(ptr,(x,u,xyz,tr,obs,cost,J,block,out)))
    if rc:raise ArithmeticError(rc)
    region=block[:b*5*12*49].reshape(-1,12,49)
    tcp=block[b*5*12*49:].reshape(-1,3,48)
    assert np.isfinite(tr).all() and np.isfinite(tcp).all()and np.isfinite(J).all()
    return dict(tr=tr,J=J,region=region,tcp=tcp,score=cost,U=out)
def simulate(p,co,cmd,goal,refresh=3):
    return forecast_native(p,co,schedule_open(cmd),10,xyz=goal[500:].copy(order="C"),sub=2,refresh=refresh,traces=True)
def controls(first,last=47):
    assert 10<=first<last-6
    points=np.linspace(first,last,8)
    B=np.zeros((48,8));t=np.arange(first,last+1)
    for j,v in enumerate(np.eye(8)):B[first:last+1,j]=np.interp(t,points,v)
    assert np.linalg.matrix_rank(B)==8
    return B
def prefix(tr,profile,gain,r,i,dose=0.,sub=2,cut=18,rep=0):
    assert tr.task=="brake" and 10<=cut<=28
    sim=system(tr,profile,r,i,sub)
    eta=noise(r,i,48,rep,after=15)
    low=law(tr,"lead",sensor=False)
    a=Causal(tr.q0,"brake",task_axis(tr));wire=tr.q0.copy()
    kp=sim.args[0][30:36].copy()
    cmds=[];readings=[];x=[];p=[];mat=[]
    for t in range(cut+1):
        if t==2:sim.args[0][30:36]=kp*gain
        packet=np.r_[sim.x[12:18],sim.x[24:30]]+eta[t]
        cmds.append(wire.copy());readings.append(packet)
        row,b,g=a.measure(t,packet,wire,tr.target[50*t]);x.append(row);p.append(b);mat.append(g)
        new,_=step_command(low,t,packet,wire,a.axis,dose,(.12,.025))
        if t<cut:sim.step(wire,tr.e[50*t:50*t+50])
        wire=new
    # The base law uses only already fixed payload compensation and the requested path after 500 ms.
    # Do not use a simulated unobserved future packet to generate that path.
    for t in range(cut+1,48):
        cmds.append(wire.copy())
        if t<47:wire,_=step_command(low,t,np.zeros(12),wire,a.axis,0.,(.12,.025))
    return SimpleNamespace(q=tr.q0.copy(),geo=a.g,obs=np.stack(readings),cmd=np.stack(cmds),x=np.stack(x),
         pri=np.stack(p),geometry=np.stack(mat),mass=low.estimate,ref=tr.ref[::50].copy(),goal=tr.target[:,:3].copy(),
         span=int(tr.case),cut=cut)
def estimator(d,nets):
    X=[torch.as_tensor(z[None],dtype=torch.float32)for z in (d.x,d.pri,d.geometry)]
    with torch.no_grad():
        v=[model(*X,torch.zeros(1,dtype=torch.long))for model in nets]
    y=torch.stack([a[0][0]for a in v]).mean(0).numpy().astype(float)
    probability=float(torch.stack([a[-1][0,-1].sigmoid()for a in v]).mean())
    return y,probability
def initial(d,estimate=None):
    z=np.zeros(67)
    if estimate is not None:
        y,p=estimate
        z[0]=(np.median(y[5:10,15])/9.81-.39)/.21
        z[1:7]=.88*(2.*p-1.)
    else:z[0]=(d.mass-.39)/.21
    z[0]=np.clip(z[0],-1.44,1.4)
    return z
def identify(d,co,mode,estimate=None,loops=4,weight=0.):
    # The first two intervals precede the gain change. A static effective parameter is fitted over the prefix.
    n=d.cut;target=d.obs[1:]
    z=initial(d,estimate);center=z.copy();dim=HDIMS[mode]
    limit=np.ones(67);limit[0]=1.51;limit[1:7]=2.80
    weights=np.ones(dim)*3.
    weights[0]=.7;weights[1:7]=1.
    model=lambda v:model_vector(d.geo,v,mode,hard=False)
    cmd=schedule_open(d.cmd[:n])
    def phase(z,grad):
        ans=forecast_native(model(z),co[:n],cmd,0,job=72,refresh=3)
        error=(target-ans["obs"])/TOL
        J=ans["H"][:,:,:dim]/TOL[:,None]
        if weight:
            assert estimate is not None
            teacher=estimate[0][1:,:12]
            scale=np.array([.005,.005,.006,.01,.01,.012,.012,.024,.028,.005,.009,.004])
            extra=(teacher-ans["Y"][:,12:24])/scale
            A=ans["D"][:,12:24,:dim]/scale[:,None]
            error=np.column_stack((error,weight*extra));J=np.concatenate((J,weight*A),1)
        denom=np.sqrt(1.+(error/4.)**2)
        obj=float((32.*(denom-1)).sum()+weights@((z-center)[:dim]**2))
        W=1./np.sqrt(denom)
        return obj,(error*W).ravel(),(J*W[...,None]).reshape(-1,dim)
    score,r,J=phase(z,True);start=score;steps=0
    for j in range(loops):
        H=J.T@J+np.diag(weights)
        dz=np.linalg.solve(H,J.T@r-weights*(z-center)[:dim])
        for h in (1.,.4,.15):
            cand=z.copy();cand[:dim]+=h*dz
            cand=np.clip(cand,-limit,limit)
            test=phase(cand,True)
            if test[0]<score:
                score,r,J=test;z=cand;steps+=1;break
        else:break
    return model(z),dict(score=score,start=start,steps=steps,z=z)
def trial(r,i,gain,dose,sub,rep,cut=18):
    tr,program,kp=material(r,i,"brake",gain,"dev"if r%100>=31 else "fit")
    d=prefix(tr,program,kp,r,i,dose,sub,cut,rep)
    return d,prepare(d.q,d.ref,knots=4)
