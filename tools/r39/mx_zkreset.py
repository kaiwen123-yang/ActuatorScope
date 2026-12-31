"""Finite-difference test of the new 25th-packet kernel and old-menu transfer."""
from zk_forecast import *
from mx_qymenu import name,GRID
from mx_flow import Task,DIR,dep,result,verify
from qx_stats import export,compare,receipt
from pathlib import Path
import sys
VERSIONS=("prior","shift","surface","joint","joint_state","fixed_gain","early")
def cases(a,d,m,nets):
    co=expansion_by_stamp(a.ref,25);mu,sd=belief(d,nets)
    h=a.infer(m[2]);baseline=HYPOTHESES[h];prior=surface(a,d);mat=surface(a,d,mu)
    def call(z,p,x=None):return make(a,d,z,p,x,co)
    return [call(baseline,prior),call(mu[:6],prior),call(baseline,mat),call(mu[:6],mat),
            call(mu[:6],mat,mu),call(0.,prior),call(0.,mat,mu)]
def check(w):
    rng=np.random.default_rng(48222)
    basis=np.ascontiguousarray(np.maximum(0.,1.-abs(np.arange(39.)[:,None]-np.linspace(0,38,8))/5.8))
    a=rng.normal(size=(8,6));ray=basis@a;step=1.e-7
    U=sim(w,basis=basis,log=True);A=sim(w,-step*ray,log=True);B=sim(w,step*ray,log=True)
    g=(B["y"][:30]-A["y"][:30])/(2*step)
    j=U["G"]@a.ravel()
    v=U["jac"]@a.ravel()
    ix=np.r_[0,3:5,12:24,6:12]
    truth=(B["h"][:,ix]-A["h"][:,ix])/(2*step)
    truth[:,1:3]*=1000
    ratio=lambda t,y:np.linalg.norm(t-y)/max(np.linalg.norm(y),1.e-9)
    return np.array([ratio(j,g),ratio(j[:4],g[:4]),ratio(v,truth),ratio(v[:,15:],truth[:,15:]),
                     abs(U["y"]-sim(w)["y"]).max()])
def collect(r,i,m,w,nets):
    s=sw_sample(r,i);a,d=prep(s,m,w,r,i)
    with np.load(verify(DIR/"qymenu"/name(r,i))/"legal.npz")as z:
        np.testing.assert_array_equal(d["cmd"],z["cmd"][0]);moves=z["moves"][0,[0,1,6],5:]
    variants=cases(a,d,m,nets)
    waves=[]
    for v in variants:
        y=[]
        for z in moves:
            q=sim(v,z,log=True)
            y.append(wave(q["h"],v["args"][4]))
        waves.append(y)
    plant.robot.cache_clear()
    return np.stack(waves),check(variants[4])
def bid(r,i):return name(r,4*(i//4))
def pack_batch(r,i,out):
    m=load_control(["fuse"]);w=weigh()[0][0];nets=ensemble("joint")
    waves,tests=zip(*(collect(r,j,m,w,nets)for j in range(i,i+4)))
    assert np.isfinite(waves).all()and np.isfinite(tests).all()
    np.savez(out/"sealed.npz",waves=waves,checks=tests)
    result(dict(root=r,start=i,methods=VERSIONS))
def grade(out):
    metrics=[];checks=[]
    for r,i in GRID:
        with np.load(dep(bid(r,i))/"sealed.npz")as a:
            v=a["waves"][i%4];checks.append(a["checks"][i%4])
        with np.load(verify(DIR/"qyarena"/name(r,i))/"truth.npz")as a:
            y=np.concatenate((a["wave"][0],a["cmd"][0]),-1)[:,[0,1,6]]
        e=v[:,None]-y
        def rms(a):return np.sqrt(np.square(a).mean(axis=tuple(range(1,a.ndim))))
        signal=lambda v:[rms(v[...,s])*unit for s,unit in [(0,1.),(slice(3,9),1.),(slice(9,15),1.),(slice(43,49),1000.)]]
        metrics.append(np.stack([*signal(e),*signal(e[:,:,1:]-e[:,:,:1])],axis=1))
    fields=["F","I","T","U"]
    rec,ci=compare(VERSIONS,np.stack(metrics),fields+["d"+k for k in fields],
             [("joint_state",k)for k in VERSIONS if k!="joint_state"])
    for a in rec:a["group"]=a["group"].replace("r31","r51").replace("r32","r52")
    export(out/"errors.csv",rec);export(out/"pairs.csv",ci)
    a=np.stack(checks);assert a[:,-1].max()<1.e-8
    result(dict(roots=[4070051,4070052],n=len(checks),step_rad=1.e-7,
          labels=["score","task","trajectory","command","primal_max"],
          quantile=np.quantile(a,[.50,.95,1.],axis=0).tolist(),exceed_1pct=(a>.01).sum(0).tolist()))
def plan():
    f=receipt("zkstate")+PORT+("qx_stats.py","mx_qymenu.py")
    jobs={bid(r,i):Task("mx_zkreset.py",(r,i),files=f+tuple(DIR/"qymenu"/name(r,t)/"done.json" for t in range(i,i+4)))for r,i in GRID if i%4==0}
    jobs["summary"]=Task("mx_zkreset.py",("grade",),tuple(jobs),files=receipt("qyarena"))
    return jobs
if __name__=="__main__":
    out=Path(os.environ["MX_OUT"])
    if sys.argv[1]=="grade":grade(out)
    else:pack_batch(int(sys.argv[1]),int(sys.argv[2]),out)
