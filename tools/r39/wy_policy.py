"""All candidate construction takes place on one packet history. No teacher values are inputs."""
from mx_wdtrial import (setup,load,inputs,predict,encode,retained,prior,step,smaller,matched,
              precommit,gate_model,request,collect,nominal,old,packseq,solve,np)
from mx_wyfit import load as load_wire,predict as wire_forecast,KINDS
from mx_wykernel import operator
from mx_ztfit import predict as old_forecast
from ze_expand import anchored
from zx_joint import cdata,Cforecast,load_C
from zv_fast import build
from zr_mask import prefix,blind
ARMS=("original","model","controller","joint")
EXTRA=tuple(k for k in KINDS if k!="joint")+("equal_pose","plain_C","joint36","same_old","same_new")
OPTIONS=("hold","nr","wide","short","previous","primary",*EXTRA,
         *(mark+"_"+arm for mark in ("natural","pulse","blind","pulse_blind")for arm in ARMS))
def estimates(x,K,base,nets):
    d=build(x);out={}
    for k,m in {"classic":base,**nets}.items():
        v=old_forecast(d,m)if k=="classic"else wire_forecast(d,K[None,None],m,full=True)
        a={key:v[key][0,0].astype(float)for key in ("G","sd","prob","spread","z")}
        a["units"]=m[0][1]["g0"]
        out[k]=a
    return out
def bridge(x,b,policy,net,flat=False):
    # Do not pass the predicted fourth member into the fixed external nonlinear checks.
    R=x["response"].copy()
    R[0]=.5*(R[0]+b["G"]);R[3]=b["G"]
    aug=dict(x,response=R,corrected=b["z"])
    c=Cforecast(cdata(aug,flat),policy)
    if flat:
        f=encode({k:v[None,None]for k,v in aug.items()},False)
    else:f=inputs(aug)
    assert abs(f["L"][0,0]-c["L"][:,12:]).max()<1.e-10
    return c,predict(f,net)[0,0]
def action(ctx,b,c,q):
    a,d=retained(ctx,b,c)
    y,meta=step(ctx,b,c,a,d,q)
    return smaller(ctx,y,.65),y,meta["valid"]
def package():
    m,weights,n,reader,B,C=setup()
    return m,weights,(n,reader,B,C,load("joint"),{k:load_wire(k)for k in KINDS},
              load_C("equal"),load_C("nocross"),gate_model())
def choose(agent,obs,models,full=False):
    n,prior_net,B,C,net,learned,equal,nocross,gate=models
    ctx,H=anchored(agent,obs,n,prior_net)
    x=ctx[-1];K=operator(ctx[0][0])
    e=estimates(x,K,B,learned if full else {"joint":learned["joint"]})
    b=e["classic"];h=e["joint"]
    c=Cforecast(cdata(x),C);q=predict(inputs(x),net)[0,0]
    u,w=bridge(x,h,C,net);v,x0=bridge(x,b,C,net)
    count=[];variants={}
    def add(k,B1,C1,Q):
        z,f,o=action(ctx,B1,C1,Q);count.append(o);variants[k]=z
        return f
    add("original",b,c,q);add("model",h,c,q);add("controller",b,v,x0)
    raw=add("joint",h,u,w)
    assert tuple(variants)==ARMS
    info=dict(solved=sum(count),programs=len(count))
    if full:
        for k in KINDS:
            if k!="joint":add(k,e[k],*bridge(x,e[k],C,net))
        add("equal_pose",h,*bridge(x,h,equal,net,True))
        add("plain_C",h,*bridge(x,h,nocross,net))
        variants["joint36"]=smaller(ctx,raw,.36)
        a,j,keep=matched(ctx,variants["original"],variants["joint"])
        variants.update(same_old=a,same_new=j)
        assert tuple(variants)==ARMS+EXTRA
        _,_,err,z=prior(ctx,b,c)
        wide=solve(ctx,{"G":H[0]},mode="wide")["z"]
        variants.update(short=smaller(ctx,z,.36),wide=wide)
        info.update(solved=sum(count),programs=len(count),matched=int(keep),prior=err,
            change=float(abs(c["L"]-u["L"]).max()),effect=float(abs(x["response"][0]-h["G"]).max()))
    return variants,info
def commit(s,m,w,r,i,models):
    gate=models[-1]
    take=precommit(s,m,w,r,i,gate)[0]
    branch=int(take[-1]);agent,origin,pkt=nominal(s,m,w,r,i)
    nr=old(agent,pkt,m)[0]
    arms=[];logs=[];pres=[]
    for tap,mask in ((0,False),(2,False),(0,True),(2,True)):
        a,d=blind(*prefix(s,m,w,r,i,tap))if mask else collect(s,m,w,r,i,tap)
        np.testing.assert_array_equal(take,request(d,gate)[0])
        if not mask:pres.append(d["cmd"])
        np.testing.assert_array_equal(pres[0][:20],d["cmd"][:20])
        choices,info=choose(a,d,models,full=not mask and int(tap>0)==branch)
        arms.append(choices);logs.append(info)
    base=arms[branch]
    a=[np.zeros_like(nr),nr,base["wide"],base["short"],base["original"],base["joint"]]
    a.extend(base[k]for k in EXTRA)
    pulse=[0,0]+[2*branch]*(len(a)-2)
    for j,u in enumerate(arms):
        a.extend(u[k]for k in ARMS);pulse.extend([2*(j%2)]*4)
    logs0=logs[branch].copy()
    for key in ("solved","programs"):logs0[key]=sum(u[key]for u in logs)
    values=np.stack(a)
    assert values.shape==(len(OPTIONS),39,6)and np.isfinite(values).all()
    assert abs(values).max()<=.005001 and not values[2:,:5].any()
    assert abs(abs(base["same_old"]).max()-abs(base["same_new"]).max())<1.e-10
    np.testing.assert_array_equal(pres[0],origin["cmd"])
    return dict(actions=values,tap=np.array(pulse),cmd=pres[1],origin=pres[0],choice=take,**logs0)
