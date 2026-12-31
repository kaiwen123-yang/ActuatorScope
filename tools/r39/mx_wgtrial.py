"""Six-axis comparison: observe 15 packets to plan, optionally ingest new evidence before a second revision.
The controller never sees privileged target arrays. All 12 executions use the same external hard assessment."""
import json,os,sys
from pathlib import Path
import numpy as np
from mx_flow import DIR,Task,verify,result,dep
from wg_world import check
from wg_paths import play,load_control,weigh,sw_sample,plant,prefix,packseq
from wg_decision import (PRE,setup,prepare,feed,masked,load,single,load_field,retained,step,smaller,predict,inputs,belief)
from mx_zxtrial import nominal,old,tag,adjust,export,tables,joint_contact
from mx_wdtrial import prior
from zh_bank import system
from zk_io import episode
from zk_solve import wrap
from zu_search import solve
from ze_expand import anchored
from zx_joint import Bforecast,Cforecast,cdata
from jx_episode import latent
ROOTS=(4250031,4250032)
GRID=tuple((r,i)for r in ROOTS for i in range(72))
EARLY=("hold","five","small","early","active","physics","surface","single","noise","seven","equal","no_pose","late","brief","dual_full")
READ=("hold","early","active")
NAMES=EARLY+tuple(v+"_"+s for v in READ for s in ("masked","read","risk"))+("wide","short","nr")
SOURCES=PRE+("mx_wgtrial.py","mx_wdtrial.py","mx_zxtrial.py","jx_episode.py")
def actor(aa,d,n,reader,B,C,field):
    ctx,H=anchored(aa,d,n,reader)
    x=ctx[-1]
    b=Bforecast(x,B);c=Cforecast(cdata(x),C)
    A,d0,gap,z=prior(ctx,b,c)
    q=predict(inputs(x),field)[0,0]
    y,_=step(ctx,b,c,A,d0,q)
    return ctx,H,z,smaller(ctx,y,.65),gap
def commit(r,i,s,m,w,n,reader,B,C,early_model,field):
    a,d=prefix(s,r,i,m,w)
    mu,sd=single(d,early_model)
    early,info=prepare(a,d,mu,True,True)
    assert tuple(early)==EARLY
    empty=np.zeros((39,6));rows=[(value,empty)for value in early.values()]
    estimates=[];prefixes=[];cache={}
    for v in READ:
        u=early[v];key=u.tobytes()
        if key not in cache:
            obs=play(s,m,w,r,i,u,prepare=True)
            blind=masked(s,m,w,r,i,u)
            np.testing.assert_array_equal(obs[1]["cmd"][:20],blind[1]["cmd"][:20])
            ctx,H,regular,risk,check0=actor(*obs,n,reader,B,C,field)
            from wg_decision import final
            blocked=final(*blind,n,reader,B,C)
            g=belief(obs[1],n)[0][-1]
            if v=="hold":
                wide=solve(ctx,{"G":H[0]},mode="wide")["z"]
                little=smaller(ctx,regular,.36)
            cache[key]=(blocked,regular,risk,g,obs[1]["cmd"],check0)
        b,y,f,g,cmd,delta=cache[key]
        for action in (b,y,f):rows.append((u,action))
        estimates.append(g);prefixes.append(cmd)
    who,h,p=nominal(s,m,w,r,i);nr=old(who,p,m)[0]
    np.testing.assert_array_equal(h["cmd"],prefixes[0])
    for z in (wide,little,nr):rows.append((early["hold"],z))
    u,z=map(np.stack,zip(*rows))
    assert u.shape==(len(NAMES),49,6)and z.shape==(len(NAMES),39,6)
    assert np.isfinite([*u]).all()and np.isfinite(z).all()
    assert not u[:,:3].any()and not z[:-1,:5].any()and np.max(abs(u[:,10:]+z))<=.005001
    return dict(u=u,z=z,signals=prefixes,shift=estimates,check=max(v[-1]for v in cache.values()),**info)
def lock(r,i,out):
    m,ws,n,reader,B,C=setup()
    early_model=load("joint");field=load_field("joint");s=sw_sample(r,i)
    v=packseq([commit(r,i,s,m,w[0],n,reader,B,C,early_model,field)for w in ws])
    np.savez(out/"ready.npz",**v)
    result(dict(root=r,parent=i,keys=NAMES))
def execute(r,i,out):
    m=load_control(["fuse"]);ws=weigh();s=sw_sample(r,i)
    d=np.load(dep(tag(r,i))/"ready.npz")
    values=[];calls=0;reference=[]
    for h,w in enumerate(ws):
        terms=[]
        for rep in (0,1):
            for sub in (2,4):
                memo={};block=[];issued={}
                for k,(u,z)in enumerate(zip(d["u"][h],d["z"][h])):
                    uid=u.tobytes();key=(uid,z.tobytes())
                    if key not in memo:
                        if NAMES[k]=="nr":
                            a=episode(s,m,w[0],r,i,0,wrap(z),sub=sub,rep=rep)
                            y,cmd=a["y"],a["cmd"]
                        else:y,cmd=play(s,m,w[0],r,i,u,z,sub,rep)
                        if not k:
                            common=cmd[:18]
                            if h==0 and sub==2:
                                item=episode(s,m,w[0],r,i,rep=rep)
                                reference.append(max(abs(y-item["y"]).max(),abs(cmd-item["cmd"]).max()))
                        np.testing.assert_array_equal(cmd[:18],common)
                        if uid in issued and NAMES[k]!="nr":np.testing.assert_array_equal(issued[uid],cmd[:30])
                        else:issued[uid]=cmd[:30]
                        if sub==2:
                            for v,keyname in enumerate(READ):
                                if uid==d["u"][h,NAMES.index(keyname)].tobytes():
                                    np.testing.assert_array_equal(cmd[:25],d["signals"][h,v])
                        memo[key]=y;calls+=1
                    block.append(memo[key])
                terms.append(block)
        values.append(terms)
    assert np.isfinite(values).all()and max(reference)<1.e-8
    np.savez(out/"actual.npz",y=values)
    result(dict(root=r,parent=i,calls=calls,checks=len(reference),gap=max(reference)))
def report(out):
    plans=[];scores=[];status=[]
    for r,i in GRID:
        t=tag(r,i);q=dep("v"+t)
        scores.append(np.load(q/"actual.npz")["y"]);plans.append(dict(np.load(dep(t)/"ready.npz")))
        status.append(json.loads((q/"result.json").read_text()))
    d=packseq(plans);y=np.stack(scores)
    idx=NAMES.index
    pairs=[("five",v)for v in ("physics","surface","small","single","seven","noise","late","equal","no_pose","hold_read","wide","nr")]
    pairs.extend([(a+"_"+v,b+"_"+v)for a,b in (("early","hold"),("active","hold"),("active","early"))for v in ("read","risk")])
    pairs.extend([(v+"_read",v+"_masked")for v in READ])
    s=tables(out,"ramp",y,NAMES,pairs,{"all":list(range(1,len(NAMES))),"early":list(range(1,len(EARLY)))})
    adjust(out,"g3")
    eta=np.array([latent(r,i)[2].mean()-1. for r,i in GRID])
    true=np.array([latent(r,i)[0] for r,i in GRID])
    rows=[]
    for i,name in enumerate(NAMES):
        z=d["z"][:,:,i];u=d["u"][:,:,i]
        delta=u.copy();delta[:,10:]+=z
        rows.append(dict(method=name,histories=len(y)*3,early=(abs(u).max((-2,-1))>1.e-10).sum(),
                  late=(abs(z).max((-2,-1))>1.e-10).sum(),dose_mrad=abs(delta).max((-2,-1)).mean()*1000.,
                  first=int(joint_contact(y[:,0,0,i],y[:,0,0,0])["joint"].sum())))
    export(out/"motion.csv",rows)
    rows=[]
    for j,v in enumerate(READ):
        f=d["shift"][:,:,j]
        h=np.where(abs(f)<=.045,0,np.where(f>0,2,1))
        rows.append(dict(history=v,n=len(y),trials=f.size,correct=int((h==true[:,None]).sum()),mae=abs(f-eta[:,None]).mean()))
    export(out/"belief.csv",rows)
    effect=[];rng=np.random.default_rng(63047)
    W=np.hstack([rng.multinomial(72,np.full(72,1./72),size=16000)for r in ROOTS])/144.
    for metric in ("full_N","slide_N","task","joint","over5"):
        def fetch(k,t):return s[metric][:,idx(k+"_"+t)].astype(float)
        for a,b in (("early","hold"),("active","hold"),("active","early")):
            total=fetch(a,"read")-fetch(b,"read")
            direct=fetch(a,"masked")-fetch(b,"masked")
            extra=(fetch(a,"read")-fetch(a,"masked"))-(fetch(b,"read")-fetch(b,"masked"))
            assert abs(extra+direct-total).max()<1.e-9
            for q,delta in (("net",total),("masked",direct),("interaction",extra)):
                lo,hi=np.quantile(W@delta,[.025,.975])
                effect.append(dict(metric=metric,arm=a,reference=b,component=q,n=len(y),delta=delta.mean(),low=lo,high=hi))
    export(out/"effects.csv",effect)
    result(dict(roots=ROOTS,n=len(y),rules=len(NAMES),logical=len(y)*12*len(NAMES),calls=sum(q["calls"]for q in status),
          checks=sum(q["checks"]for q in status),gap=max(q["gap"]for q in status),direction=float(d["check"].max()),
          info_fd_median=float(np.median(d["gap"])),info_fd_max=float(d["gap"].max()),fd_over_01=int((d["gap"]>.01).sum())))
def plan():
    jobs={}
    for r,i in GRID:
        k=tag(r,i);jobs[k]=Task("mx_wgtrial.py",("plan",r,i),files=SOURCES)
        jobs["v"+k]=Task("mx_wgtrial.py",("score",r,i),(k,))
    jobs["summary"]=Task("mx_wgtrial.py",("report",),tuple(jobs))
    return jobs
if __name__=="__main__":
    out=Path(os.environ["MX_OUT"])
    if sys.argv[1]=="report":report(out)
    else:dict(plan=lock,score=execute)[sys.argv[1]](int(sys.argv[2]),int(sys.argv[3]),out)
