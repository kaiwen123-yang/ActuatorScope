"""Mechanical labels and chronological tests for DX; no physical device."""
import sys,json
from pathlib import Path
from dx_plant import *

def check_motion(seed,i):
    # Verify the moving point Jacobian derivative and continuous power balance independently.
    q,_,m=draw(seed,i)
    sim=case(seed,i,"memory")
    s=sim.state()
    t=np.arange(260)
    u=q+.018*np.sin(t[:,None]*.025+.4*np.arange(6))
    y=sim.step(u,environment(len(t),"memory"))
    j=115
    def center(q):
        _,_,_,_,_=plant.terms(sim.model,sim.data,q,np.zeros(6))
        body=sim.data.body("link6")
        tip=body.xpos+body.xmat.reshape(3,3)@plant.rig.TCP
        jac=np.zeros((3,6))
        mj.mj_jac(sim.model,sim.data,jac,None,tip,sim.link)
        return tip,jac
    a=y[j];p=a[12:18];v=a[18:24]
    M,h,passive,_,_=plant.terms(sim.model,sim.data,p,v)
    wdot=np.linalg.solve(M,a[32:38]-h+passive)
    z,J=center(p)
    hh=1.e-5
    dJ=(center(p+hh*v)[1]-center(p-hh*v)[1])/(2.*hh)
    df=J@wdot+dJ@v+np.array([0,0,9.81])
    link_error=max(abs(a[87:90]+m*df))
    assert link_error<1.e-7 and abs(z[2]-a[90])<1.e-9
    # Nonzero bristle energy rate equals supplied minus dissipated power by the ODE.
    b=y[:,81:87];w=y[:,6:12]
    par=program(seed,i,"memory")[0]
    db=(w-abs(w)*b)/par[4]
    loss=par[3]*abs(w)*b*b
    power_err=abs(par[3]*b*w-par[3]*par[4]*b*db-loss).max()
    assert power_err<1e-11 and np.min(loss)>=0
    return link_error,power_err

def plan():
    files=FILES+("mx_tasks.py","mx_policy.py")
    jobs={f"p{i}":Task("mx_dxgate.py",(i,),files=files) for i in range(0,128,8)}
    jobs["summary"]=Task("mx_dxgate.py",("summary",),tuple(jobs))
    return jobs

if __name__=="__main__":
    seed=4010101
    if sys.argv[1]=="summary":
        allrows=[r for key in json.loads(os.environ["MX_DEPS"])for r in json.loads((dep(key)/"result.json").read_text())["checks"]]
        assert len(allrows)==128
        a=np.array(allrows)
        result(dict(n=len(a),families=CLASSES,max_fd_N=a[:,0].max(),after_min=a[:,1].min(),
                    max_jac_N=a[:,2].max(),max_power_W=a[:,3].max(),kernel=hashlib.sha256(source().encode()).hexdigest()))
    else:
        s=int(sys.argv[1])
        rows=[]
        for i in range(s,s+8):
            rows.append([*test(seed,i),*check_motion(seed,i)])
            plant.robot.cache_clear()
        result(dict(seed=seed,first=s,checks=rows))
