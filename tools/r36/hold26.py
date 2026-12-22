"""Extend the E26H frozen dual-exit plans to 10 s; audit speed failures and one long-time counterexample."""
from common import *
import engine26 as e, dual26 as h, replica26 as alt, score26 as r, tether26 as w, sense26 as s
import drop26 as dr, control26 as p, validate26 as v, jointnet as n
import sys
from concurrent.futures import ProcessPoolExecutor
ROOT=e.ROOT/"dual10"
ROOT.mkdir(exist_ok=True)
def signature():
    return np.array([sha(Path(__file__)),*h.sig()])

def longscore(sim,y,axis):
    # Common 1 ms samples from 1100 through 11099; same absolute thresholds as E26C.
    end=11100
    T=y[1100:end,45]
    sub=np.cumsum(np.r_[0.,T])
    val=w.evaluate(sim,np.vstack([y[:3100],y[end:]]),axis)
    val[0]=((sub[20:]-sub[:-20])/20).min()
    val[1:4]=T.min(),T.mean(),y[:,45].max()
    I=y[:,24:30]
    val[4]=(abs(I)/s.a.IMAX).max()
    val[5]=(abs(y[:,30:36])/s.a.CAP).max()
    val[6]=((I[1100:end]**2).mean(0)**.5/s.a.IMAX).max()
    displacement=y[:,42:45]-sim.nominal.tip0
    val[7]=float(np.linalg.norm(displacement,axis=1).max())*1000
    val[8]=float(np.linalg.norm(displacement-(displacement@axis)[:,None]*axis,axis=1).max())*1000
    val[9]=y[:,46].max()
    q=y[:,12:18];limits=sim.model.jnt_range
    val[10]=np.any((q<limits[:,0])|(q>limits[:,1]))
    val[11]=np.any(abs(y[:,36:42])>s.a.CAP,axis=1).mean()
    val[15]=(I**2).sum(0).max()*.001
    # Column 16 is unused in this audit.
    return val[:16]

def extend(sim,cmd,teacher,axis):
    u=np.vstack([cmd[:3100],np.repeat(cmd[3099:3100],8000,0),cmd[3100:]])
    wire=np.r_[axis,w.KSPRING,w.DAMPING]
    normal=sim.run(teacher,u,4,wire=wire)
    sensed=sim.run(teacher,u[:11101],4,wire=wire,release=11100)
    data=sensed[11099:11101]
    packets=np.column_stack([data[:,45],np.rint(data[:,:6]/.0005)*.0005,np.rint(data[:,24:30]/.01)*.01])
    exit_schedule=dr.response(sim,np.vstack([u[:3100],u[11100:]]),packets,5)
    cmd_exit=np.vstack([u[:11100],exit_schedule[3100:]])
    sudden=sim.run(teacher,cmd_exit,4,wire=wire,release=11100)
    np.testing.assert_array_equal(sudden[:11100],normal[:11100])
    return np.stack([longscore(sim,a,axis) for a in (normal,sudden)])

def trial(i):
    path=ROOT/f"{i}.npz"
    source=h.ROOT/f"{i:03d}.npz"
    stamp=np.array([*CODE,sha(source)])
    if path.exists():
        check(np.array_equal(np.load(path)["sig"],stamp),"resume")
        return
    mass,q,axis,teacher,hist,_=s.parent(h.SEED,i)
    sim=e.Simulator(mass,q)
    cmds,_,poses,levels=p.candidates(sim,axis,h.SEED,i)
    cache={};results={};failure=[]
    with np.load(source) as f:
        check(np.array_equal(f["sig"][:-1],h.sig()),"source")
        for method in h.MODELS:
            keys=[method+"_"+str(z) for z in SEEDS] if method in ("B","plain","random") else [method]*3
            for mi,menu in enumerate(p.MENUS):
                name=menu+"_"+method
                ids=[int(f["selected_"+k][mi,1]) for k in keys]
                out=[]
                for idx in ids:
                    if idx not in cache:
                        cache[idx]=np.zeros((2,16)) if idx<0 else extend(sim,cmds[idx],teacher,axis)
                    out.append(cache[idx])
                results[name]=np.stack(out)
        # On the original 2 s B decisions, separate model error from time discretization error.
        idx=int(f["selected_B_3601"][2,1])
        if idx>=0 and not w.feasible(f["B_3601"][2,1,1]):
            params=np.load(h.ROOT/"est.npz")["B_3601"][i].reshape(2,6)
            failure=[float(h.contingent(sim,th,cmds[idx],axis,sub)[13])
                       for th,sub in ((params,2),(params,4),(teacher,2),(teacher,4),(teacher,8))]
    save(path,sig=stamp,failure=np.array(failure),**results)

def stability():
    mode="burst";i=4
    mass,q,norm,teacher,_,_=s.parent(p.ROOTS[mode],i)
    sim=e.Simulator(mass,q)
    with p.read(mode,i) as source:
        idx,_=r.decision(source,w.TEAM,"B",3601,.02)
        b=source["theta_B_3601"].reshape(2,6)
    cmds=p.candidates(sim,norm,p.ROOTS[mode],i)[0]
    cmd=cmds[idx]
    wire=np.r_[norm,w.KSPRING,w.DAMPING]
    values={}
    for name,d in (("teacher",teacher),("B",b),("nominal",np.zeros_like(teacher))):
        system=s.a.Plant(mass,q,d)
        y=sim.run(d,cmd,4,wire=wire)
        def fun(x):
            mat,_,_,jac,pos=s.a.terms(system.model,system.data,x[12:18],x[18:24])
            length=norm@(system.tip0-pos)
            force=max(0.,w.KSPRING*length-w.DAMPING*(norm@jac@x[18:24])) if length>0 else 0.
            return system.rhs(x.reshape(5,6),cmd[3000],force*norm)[0].ravel()
        h0=np.eye(30)*1.e-7
        diag=[]
        for cut in (1500,2250,3000):
            x=y[cut,:30]
            G=np.stack([(fun(x+v)-fun(x-v))/(2.e-7) for v in h0],1)
            eig=np.linalg.eigvals(G)
            top=eig[np.argmax(eig.real)]
            diag.append([float(top.real),float(abs(top.imag)/(2*np.pi)),float(np.max(abs(x[18:24]))),float(np.linalg.norm(fun(x)))])
        values[name]=diag
    return {"plan_index":idx,"diagnostics":values,"columns":["max_real_s_inv","freq_Hz","peak_joint_speed","mixed_rhs_norm"]}

def score():
    rows={};issues={}
    for i in range(h.N):
        with np.load(ROOT/f"{i}.npz") as f:
            check(np.array_equal(f["sig"][:-1],CODE),"lineage")
            for key in f.files:
                if key not in ("sig","failure"):rows.setdefault(key,[]).append(f[key])
            if f["failure"].size:issues[str(i)]=f["failure"].tolist()
    result={};values={}
    for k,b in rows.items():
        x=np.stack(b,1)
        check(x.shape==(3,96,2,16) and np.isfinite(x).all(),"metrics")
        passed=w.feasible(x)
        both=passed.all(-1)
        val=both*x[:,:,0,0]
        values[k]=val
        result[k]=dict(effective_N=val.mean(),normal_N=(passed[:,:,0]*x[:,:,0,0]).mean(),
            success=both.mean(),failures=(~both).sum(1).tolist(),fail_ids=np.flatnonzero((~both).any(0)).tolist(),
            speed_fail=int((x[:,:,1,13]>3.5).any(0).sum()),worst_v=float(x[:,:,1,13].max()))
    pairs={}
    for k,x in values.items():
        if k=="team_B":continue
        d=(values["team_B"]-x).mean(0);rng=np.random.default_rng(368089)
        pairs[k]=dict(gain_N=d.mean(),ci=np.quantile(d[rng.integers(96,size=(10000,96))].mean(1),[.025,.975]).tolist(),
                      wins=int((d>1e-6).sum()),losses=int((d< -1e-6).sum()))
    report("e26i",parents=h.N,hold_s=10,table=result,pairs=pairs,speed_2s=issues,
           speed_cols=["estimate_2","estimate_4","teacher_2","teacher_4","teacher_8"],stability=stability())

if __name__=="__main__":
    verify();CODE=signature();e.compile_engine()
    if sys.argv[1]!="score":
        with ProcessPoolExecutor(int(os.getenv("AS_WORKERS",18))) as pool:
            for i,_ in enumerate(pool.map(trial,range(h.N))):
                if (i+1)%8==0:print("extended",i+1,flush=True)
    score()
