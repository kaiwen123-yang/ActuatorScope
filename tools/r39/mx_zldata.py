"""Dynamic paired response teacher, matching the posterior and the feedback controller at k=24."""
from zk_solve import (spline,support,derive,screen,direction,prep,sw_sample,load_control,weigh,
   belief,surface,make,plant,sim,wrap,wave,ensemble,SOLVE,episode,PEAK,scale_for)
from mx_flow import DIR,result,dep,Task,verify
from dx_duet import save,pack
from pathlib import Path
import numpy as np,json,os,sys
ZLFILES=SOLVE+("mx_zldata.py",)
GROUPS={"fit":(4090011,576),"cal":(4090012,96),"dev":(4090013,72)}
def batches(part):return [part+str(t)for t in range(0,GROUPS[part][1],3)]
def parent(part,j):return j if part=="dev"else 4*(j//2)+j%2
def keys(i):
    a=36*(i//12)+i%12
    return a,a+12*(1+(i//12)%2)
def reconstruct(a,d,nets,fix=True):
    mu,sd=belief(d,nets)
    W=make(a,d,mu[:6],surface(a,d),mu if fix else None)
    J=a.ref["qr"][25:]
    prior=support(a,d)
    return W,dict(past=np.concatenate([d["obs"],d["memory"]],-1),ports=d["per"],
        diag=np.r_[d["diag"],mu[:11],sd[:11]],past_peak=prior,goal=J)
def fit_angle(d,tap=None):
    return np.max(abs(d))
def basis_grid(geo,qr,generator,b,prior):
    # Same tape in both mechanisms; one optimized direction, plus a diverse continuous intervention.
    width=generator.uniform(1.4,5.)
    null=generator.uniform(.45,3.)
    u=direction([b],prior,geo,qr,width=width,null=null,axis=generator.uniform(.55,1.),bias=generator.uniform(.1,1.7))
    z,g,_,_=screen([b],u,prior)
    fallback=int(fit_angle(z)<1.e-10)
    z=u if fallback else z
    tau=np.linspace(0.,38.,generator.integers(4,14))
    mat=np.maximum(0.,1.-abs(np.arange(39)[:,None]-tau)/(tau[1]-tau[0]))
    random=mat@generator.standard_normal((len(tau),6))
    if generator.random()<.5:
        focus=generator.uniform(0.,38.)
        random*=np.exp(-.5*((np.arange(39)-focus)/generator.uniform(2.,10.))**2)[:,None]
    scale=scale_for(b)
    random*=scale
    random*=np.exp(generator.uniform(np.log(.000035),np.log(.0014)))/max(1.e-10,abs(random).max())
    assert fit_angle(random)>1.e-8
    if fit_angle(z)<1.e-10:z=random[:,::-1]*.4
    z*=min(1.,.00225/fit_angle(z))
    return np.stack((z*0,z,-z,.25*z,1.75*z,random,-random)),fallback
def virtual(W,moves):
    waves=[];value=[]
    for z in moves:
        v=sim(W,z,log=True)
        y=wave(v["h"],W["args"][4])
        waves.append(y);value.append(v["y"])
    return dict(virtual=np.stack(waves),pred=np.stack(value))
def setup_pair(split,seq,m,w,nets):
    r=GROUPS[split][0];i=parent(split,seq);s=sw_sample(r,i)
    seen=[]
    for t in keys(i):
        a,d=prep(s,m,w,r,t)
        W,pre=reconstruct(a,d,nets)
        if not seen:
            b=derive(W,spline())
            moves,fb=basis_grid(a.geom,a.ref["qr"][25:],np.random.default_rng([r,i,731]),b,pre["past_peak"])
        else:
            np.testing.assert_array_equal(pre["past"][:20],seen[0]["past"][:20])
            np.testing.assert_array_equal(d["cmd"][:21],seen[0]["cmd"][:21])
        seen.append(dict(**pre,**virtual(W,moves),cmd=d["cmd"]))
    plant.robot.cache_clear()
    return dict(**pack(seen),moves=moves,fallback=fb)
def prepare(split,j,out):
    m=load_control(["fuse"]);w=weigh()[0][0];nets=ensemble("joint")
    d=pack([setup_pair(split,t,m,w,nets)for t in range(j,j+3)])
    assert all(np.isfinite(q).all()for q in d.values())
    save(out/"legal.npz",**d)
    result(dict(split=split,seq=j,zero=int(d["fallback"].sum())))
def execute(split,j,out):
    m=load_control(["fuse"]);w=weigh()[0][0];r=GROUPS[split][0]
    a=dict(np.load(dep("pre"+split+str(j))/"legal.npz"));rows=[]
    for ii in range(3):
        i=parent(split,j+ii);s=sw_sample(r,i);pairs=[]
        for h,t in enumerate(keys(i)):
            lab=[]
            for z in a["moves"][ii]:
                q=episode(s,m,w,r,t,z=wrap(z))
                np.testing.assert_array_equal(a["cmd"][ii,h],q["cmd"][:25])
                if lab:np.testing.assert_array_equal(lab[0]["trace"][:25],q["trace"][:25])
                lab.append(q)
            pairs.append(pack(lab))
        rows.append(pack(pairs));plant.robot.cache_clear()
    d=pack(rows);assert all(np.isfinite(q).all()for q in d.values())
    save(out/"labels.npz",truth=d["trace"][...,25:,:],y=d["y"],index=[parent(split,j+t)for t in range(3)])
    result(dict(split=split,seq=j,calls=42))
def summary():
    info={}
    for split,(r,n)in GROUPS.items():
        seq=np.concatenate([np.load(dep(k)/"labels.npz")["index"]for k in batches(split)])
        assert seq.tolist()==[parent(split,j)for j in range(n)]
        fb=sum(json.loads((dep("pre"+k)/"result.json").read_text())["zero"]for k in batches(split))
        info[split]=dict(root=r,n=n,families=np.bincount(seq%4,minlength=4).tolist(),fallback=fb)
    result(dict(groups=info,calls=14*sum(t[1]for t in GROUPS.values()),actions=7))
def plan():
    tasks={}
    for part,(r,n)in GROUPS.items():
        for j in range(0,n,3):
            k=part+str(j)
            tasks["pre"+k]=Task("mx_zldata.py",("pre",part,j),files=ZLFILES)
            tasks[k]=Task("mx_zldata.py",("act",part,j),("pre"+k,))
    tasks["summary"]=Task("mx_zldata.py",("summary",),tuple(tasks))
    return tasks
if __name__=="__main__":
    out=Path(os.environ["MX_OUT"]);flag=sys.argv[1]
    if flag=="summary":summary()
    else:dict(pre=prepare,act=execute)[flag](sys.argv[2],int(sys.argv[3]),out)
