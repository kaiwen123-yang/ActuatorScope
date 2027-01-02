"""Separately enable the learned mass and drive gain. Use the same controller, time supports, and later observation."""
import numpy as np
from types import SimpleNamespace
from taa_control import network,posterior,infer,context,material,passage,plant,pack
from tn_arm import identify,estimator,replay
from tn_kin import initial
from tn_solver import geometry,optimize
from tq_control import later,recovery
from mx_yadirect import bound
from mx_tlfit import model as tl
from tae_information import CUT,FIRST,OBSERVE,UPDATE
from tae_control import response
from tm_program import score
from tl_plant import system,noise
VERSIONS=("physical1","mass","gain","both","all","plain","uncross","physical4","tl4","again","mixture","known")
NAMES=("hold",*VERSIONS)
def networks():
    return dict(state=network(),plain=network("plain"),uncross=network("uncross"),tl=tl("coupled"))
def post(d,co,w):
    z=initial(d)
    learned=w["state"].mean
    options={}
    for k in ("physical1","mass","gain","both","all","plain","uncross"):
        a=z.copy()
        if k in ("mass","both"):a[0]=learned[0]
        if k in ("gain","both"):a[1:7]=learned[1:7]
        if k=="all":a=learned.copy()
        if k in ("plain","uncross"):a[:7]=w[k].mean[:7]
        options[k]=a
    return options
def scenarios(d,co,nets):
    w={k:posterior(d,nets[k])for k in ("state","plain","uncross")}
    bank={}
    for k,z in post(d,co,w).items():
        bank[k]=[infer(d,co,None,m,z,1)for m in (0,2)]
    sensor=estimator(d,nets["tl"])
    bank["physical4"]=[identify(d,co,m,None,4,0.)for m in (0,2)]
    bank["tl4"]=[identify(d,co,m,sensor,4,.38)for m in (0,2)]
    bank["again"]=bank["both"]
    bank["mixture"]=bank["both"]+bank["physical4"]
    return bank
def reference(d,co,truth):
    # A diagnostic only. Independent of every inferred bank.
    z=initial(d)
    z[:7]=truth
    return [infer(d,co,None,m,z,1) for m in (0,2)]
def install(d,co,b):
    return optimize(d,co,[geometry(d,p,co,FIRST)for p,_ in b])
def finish(d,co,base,b,refresh=None):
    nxt=[]
    for j,(p,x)in enumerate(b):
        q=x["z"].copy()
        if refresh is not None:q[:7]=refresh.mean[:7]
        nxt.append(infer(d,co,None,(0,2)[j%2],q,1))
    replace=bound(recovery,START=UPDATE)
    delta,proof=replace(d,base,co,[p for p,_ in nxt])
    return delta,nxt,proof
def setting(r,i,h,den,rep,nets,group="dev"):
    tr,profile,gain=material(r,i,"brake",h,group)
    d,co=context(r,i,h,den,rep=rep,case=group,cut=CUT)
    bank=scenarios(d,co,nets)
    # This information is restricted to the diagnostic branch. The others are already fitted.
    bank["known"]=reference(d,co,np.r_[(tr.mass-.39)/.21,((1.+tr.delta[0])*gain-1.)/.18])
    data=[];cache={}
    for k in VERSIONS:
        old=bank[k]
        if id(old)not in cache:cache[id(old)]=install(d,co,old)
        u,proof=cache[id(old)]
        fb=passage(tr,profile,gain,r,i,den,rep,d.cmd+u,OBSERVE)
        view=later(d,fb,u)
        fresh=posterior(view,nets["state"]) if k=="again"else None
        z,new,other=finish(view,co,d.cmd,old,fresh)
        total=u+z
        assert not u[:FIRST].any() and not z[:UPDATE].any()
        assert abs(total).max()<=.001500001
        assert abs(d.cmd+total-d.q).max()<.12000001 and abs(np.diff(d.cmd+total,axis=0)).max()<=.02500001
        a,v=response(view,co,new,d.cmd+total)
        data.append(dict(wire=total,prefix=fb["obs"],first=old[1][1]["z"][:7],param=v[:7],forecast=a,
            cert=np.stack([proof,other])))
    v=pack(data)
    np.testing.assert_array_equal(v["wire"][3,:UPDATE],v["wire"][9,:UPDATE])
    v.update(base=d.cmd,observed=d.obs)
    return v
def generate(r,i,group="dev",spec=()):
    nets=networks()
    v=pack([setting(r,i,h,den,rep,nets,group)for h,rep,den in spec])
    plant.robot.cache_clear()
    assert all(np.isfinite(q).all() for q in v.values())
    if len(spec)==8:
        for j in (0,1,4,5):np.testing.assert_array_equal(v["wire"][j,:,:UPDATE],v["wire"][j+2,:,:UPDATE])
    return v
def actual(r,i,h,den,rep,d,group):
    tr,pr,gain=material(r,i,"brake",h,group)
    arm=system(tr,pr,r,i,den)
    u=d["base"];saved=arm.args[0][30:36].copy()
    a=arm.step(np.repeat(u[:2],50,0),tr.e[:100])
    arm.args[0][30:36]=saved*gain
    b=arm.step(np.repeat(u[2:FIRST],50,0),tr.e[100:50*FIRST])
    state=arm.state();eta=noise(r,i,48,rep,after=15)
    reference=np.r_[(tr.mass-.39)/.21,((1.+tr.delta[0])*gain-1.)/.18]
    memo={};ys=[];errors=[];gap=0.
    for j,wire in enumerate([u,*list(u+d["wire"])]):
        key=wire.tobytes()
        if key not in memo:
            arm.restore(state)
            q=arm.step(np.repeat(wire[FIRST:],50,0),tr.e[50*FIRST:])
            full=np.vstack((a,b,q))
            cost=score(tr,full,np.zeros(48))[:-1]
            prefix=full[:1250:50,np.r_[12:18,24:30]]+eta[:25]
            step=full[OBSERVE*50::50]
            truth=np.column_stack((step[:,12:30],step[:,32:38],-step[:,89]))
            memo[key]=cost,prefix,truth,full[:UPDATE*50,59:71].max(0)
        cost,obs,y,peak=memo[key]
        ys.append(cost)
        gap=max(gap,float(abs(obs[:11]-d["observed"]).max()))
        if not j:continue
        gap=max(gap,float(abs(obs-d["prefix"][j-1]).max()))
        delta=abs(d["forecast"][j-1]-y)
        def params(z):
            e=abs(z-reference)
            return [e[0]*210.,e[1:].mean()*18.]
        def features(x):
            return [x[...,6:12].mean()*1000.,x[...,18:24].mean()*1000.,x[...,24].mean()]
        errors.append([*params(d["first"][j-1]),*params(d["param"][j-1]),*features(delta[0]),*features(delta[6:]),
                      float((peak>ys[0][18:30]+1.e-7).any())])
    assert gap<1.e-12
    return np.stack(ys),np.stack(errors),len(memo),gap
