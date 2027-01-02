"""Build all virtual responses from the exact observed prefix, for either integrator and either tap."""
from mx_ycscene import prior_refs,FIELDS,load_all,packseq,sw_sample,plant
from mx_yhseries import streams,build,loadnets
from mx_yadirect import sensing
from ya_kin import info
from ze_expand import anchored
from zh_bank import Bforecast,Cforecast,cdata
from mx_ujbase import fields,T,backtrack,envs,setup,tag
from zk_io import state,controller,init_world,probe
from vb_signal import sense
import numpy as np

def init():
    setup(66742)
    allnets=loadnets()
    return load_all(),{k:allnets[k]for k in ("joint","event")}
def observe(s,m,w,r,i,den,tap=0):
    a=controller(s,m,w)
    env=init_world(s,r,i,den)
    obs=[];cmd=[];x=[]
    try:
        for k in range(25):
            y=env.sensed(k);obs.append(y)
            if not k:a.start_step(y,s[0]["d"]["m0"],s[3])
            if k==19:probe(a,tap)
            u=a.step(k,y)[0];cmd.append(u)
            x.append(sense(a,k,y,u))
            if k<24:env.advance(k,u)
    finally:env.reset_parameters()
    return a,state(a,obs,cmd),np.stack(x)
def features(a,d,h,models,nets):
    # No environment, root, apparatus index, density or future flag reaches this function.
    n,reader,B,C,gate,model=models[2:]
    ctx,H=anchored(a,d,n,reader)
    x=ctx[-1];v=ctx[0][0];geo=ctx[0][3]
    b=Bforecast(x,B);c=Cforecast(cdata(x),C)
    refs,gap,_=prior_refs(ctx,H,b,c,model)
    X,K,G,Y=info(v,x)
    M=sensing(v)
    base=np.stack([G,*[info(z["v"],x,False)for z in ctx[1][1:]]])
    check=max(gap,float(abs(M@T-K[:,49:]).max()),float(abs(X[:,:49]-x["integrated"]).max()),float(abs(Y-x["base"][0]).max()))
    assert check<1.e-7
    temp=dict(cmd=d["cmd"],references=refs,X=X,K=K.astype("f"),raw=M.astype("f"),DG=base,
              **{key:x[key]for key in FIELDS})
    # Use the same numerical batch width as the frozen reference without another history.
    branch=streams(packseq([temp,temp,temp]),nets)
    extra=build(v,temp,branch["joint"]["z"][0,:,43:49].astype(float))
    data={k:temp[k]for k in ("cmd","references","X","K","raw","DG","past","q","ref","scale")}
    data.update({f+"_"+k:z[0] for f,d0 in branch.items() for k,z in d0.items()})
    data.update(hist=h,D=extra["D"])
    states=envs(v,data)
    alpha=[];trace=[]
    for k in ("coarse","no_model"):
        ray,proof=fields(data,geo,k)
        z,sig=backtrack(states,data["past"],ray)
        alpha.append(z);trace.append(np.r_[proof,sig])
    data["alpha"]=np.stack(alpha)
    return data,v,geo,states,check
def bank(r,i,models,nets,dens=(2,4),count=3,tap=0):
    s=sw_sample(r,i);m,ws=models[:2];rows=[];error=0.
    for h,w in enumerate(ws[:count]):
        for den in dens:
            a,d,his=observe(s,m,w[0],r,i,den,tap)
            q,v,g,states,e=features(a,d,his,models,nets)
            assert np.isfinite(q["alpha"]).all()and abs(q["alpha"]@T.T).max()<=.00080001
            error=max(error,e);rows.append(q)
    plant.robot.cache_clear()
    return packseq(rows),error
def checkold(r,i,b,read):
    a,err=bank(r,i,*b,dens=(2,))
    old=read(r,i);diff={}
    for k in old:
        diff[k]=float(abs(old[k]-a[k]).max())
    return err,diff
