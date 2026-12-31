"""Exact constrained direction at execution, holding every lower feedback condition fixed.
Separate common movement and action-specific forecasts are sealed before the scoring process is created."""
from wj_inverse import prepare,strategy,F as SRC,KINDS,load as learned
from mx_wytrial import SRC as PRE
from mx_wdtrial import (sw_sample,setup,gate_model,precommit,request,load,system,old,nominal,inputs,predict,prior,step,
       solve,smaller,checked,matched,tag,load_control,weigh,packseq,episode,wrap,tables,adjust,export)
from wy_policy import bridge,action
from mx_wyfit import predict as wire,load as estimator
from mx_wykernel import operator
from zx_joint import map_to_tape
from zv_fast import build
from zs_basis import matrix,IDX
from mx_flow import DIR,verify,result,Task,dep
from pathlib import Path
from qx_stats import compare
import json,sys,os,numpy as np
ROOTS=(4350031,4350032)
GRID=tuple((r,i)for r in ROOTS for i in range(72))
NAMES=("hold","nr","wide","short","previous","wy","wy_slope","pre",*KINDS,
      "mean","seed1","seed2","seed3","full","compact","paired_old","paired_new","paired_blocked","paired_joint")
QUERIES=("previous","joint","short","wy")
OBS=("physics","wire","joint","detached","surrogate","nocross","recurrent","direct")
F=tuple(dict.fromkeys(SRC+PRE+("mx_wjcontrol.py",DIR.parents[1]/"work/experiments/r39/wj_same.md")))
def models():
    return (*setup(),gate_model(),load("joint"),estimator("joint"),estimator("slope"),{k:learned(k)for k in KINDS})
def package(x,K,m):
    z=wire(build(x),K[None,None],m,full=True)
    q={k:v[0,0].astype(float)for k,v in z.items()}
    q["units"]=m[0][1]["g0"]
    return q
def old_policies(ctx,H,b,c,x,B,S,C,bank,K):
    A,d,err,z=prior(ctx,b,c)
    full,_=step(ctx,b,c,A,d,predict(inputs(x),bank)[0,0])
    wide=solve(ctx,{"G":H[0]},mode="wide")["z"]
    h=package(x,K,B);r=package(x,K,S)
    w=action(ctx,h,*bridge(x,h,C,bank))[0];a=action(ctx,r,*bridge(x,r,C,bank))[0]
    return [wide,smaller(ctx,z,.36),smaller(ctx,full,.65),w,a,z*0.],h,err
def coefficients(actions):
    q=actions[[NAMES.index(k)for k in QUERIES]].reshape(len(QUERIES),234)
    c=np.linalg.lstsq(matrix(),q.T,rcond=None)[0]
    gap=float(abs(matrix()@c-q.T).max())
    assert gap<1.e-8 and abs(c[:12]).max()<1.e-9
    return c,gap
def plane(p,w,g,c):
    d=(w.reshape(-1,60)@c).T.reshape(len(QUERIES),39,49)
    return dict(forecast=p,delta=d,increment=(g@c).T)
def locked(s,r,i,m,w,n,reader,B,C,gate,bank,hnet,snet,nets):
    take=precommit(s,m,w,r,i,gate)[0];tap=int(take[-1])*2
    a,base,pkt=nominal(s,m,w,r,i);nr=old(a,pkt,m)[0]
    ctx,H,b,c,obs=system(s,m,w,r,i,tap,n,reader,B,C)
    np.testing.assert_array_equal(take,request(obs,gate)[0])
    x=ctx[-1];K=operator(ctx[0][0])
    orig,h,err=old_policies(ctx,H,b,c,x,hnet,snet,C,bank,K)
    vals=[np.zeros_like(nr),nr,*orig]
    q={k:v[None,None]for k,v in x.items()};candidate={};metadata=[]
    for k,net in nets.items():
        args=prepare(q,K[None,None],net[0][1])
        est,stats=strategy(args,net,wave=True)
        u=checked(ctx,map_to_tape(est["joint"][0]),b)
        vals.append(smaller(ctx,u,.65))
        if k=="joint":primary=est;full=u
        candidate[k]=dict(z=est["z"][0,0],W=est["W"][0,0],G=est["G"][0,0])
        metadata.append([stats[j]for j in ("invalid","members","same","primal","condition")])
    assert tuple(nets)==KINDS
    for m0 in (primary["mean"][0],*primary["members"][0]):
        vals.append(smaller(ctx,checked(ctx,map_to_tape(m0),b),.65))
    vals.extend([full,smaller(ctx,full,.36)])
    joint=vals[NAMES.index("joint")]
    o,z,p1=matched(ctx,vals[NAMES.index("previous")],joint)
    d,e,p2=matched(ctx,vals[NAMES.index("detached")],joint)
    vals.extend([o,z,d,e])
    moves=np.stack(vals)
    assert moves.shape==(len(NAMES),39,6)and np.isfinite(moves).all()
    assert abs(moves).max()<=.005001 and not moves[2:,:5].any()and not moves[NAMES.index("pre")].any()
    assert max(abs(abs(o).max()-abs(z).max()),abs(abs(d).max()-abs(e).max()))<1.e-10
    doses=np.full(len(NAMES),tap);doses[:2]=0
    candidate.update(physics=dict(z=x["integrated"],W=x["W"],G=x["response"][0]),wire=h)
    coef,gap=coefficients(moves)
    traces=packseq([plane(candidate[k]["z"],candidate[k]["W"],candidate[k]["G"],coef)for k in OBS])
    return dict(actions=moves,tap=doses,cmd=obs["cmd"],origin=base["cmd"],metadata=metadata,gap=max(err,gap),
                paired=[int(p1),int(p2)],**{k:v.astype("f")for k,v in traces.items()})
def lock(r,i,out):
    m,ws,*args=models();s=sw_sample(r,i)
    d=packseq([locked(s,r,i,m,w[0],*args)for w in ws])
    np.savez(out/"sealed.npz",**d)
    result(dict(root=r,parent=i,methods=NAMES,forecasts=OBS,queries=QUERIES))
def metrics(y,seq,d):
    # Evaluate each B at exactly the same four waveforms for a given parent and prefix.
    # Axes in seq: histories, conditions, actions with own hold, time, readouts.
    hold=seq[:,:,:1];truth=seq[:,:,1:]-hold
    e=d["delta"][:,None].astype(float)-truth[:,:,None]
    common=d["forecast"][:,None].astype(float)-hold
    ref=NAMES.index("pre")
    actual=y[:,:,[NAMES.index(k)for k in QUERIES]]-y[:,:,ref:ref+1]
    G=actual[...,IDX];estimate=d["increment"][:,None].astype(float)
    sign=estimate>1.e-7;risk=G[:,:,None]>1.e-7
    rms=lambda a:np.sqrt((a*a).mean((0,1,3,4,5)))
    mean=lambda a:a.mean((0,1,3,4))
    values={}
    for name,h in (("force",slice(0,1)),("current",slice(3,9)),("shaft",slice(9,15)),("command",slice(43,49))):
        values["base_"+name]=np.sqrt((common[...,h]**2).mean((0,1,3,4)))*1000.
        values["delta_"+name]=rms(e[...,h])*1000.
    values["slide_mN"]=np.sqrt(mean((estimate[...,1:2]-G[:,:,None,:,1:2])**2))*1000.
    values["miss"]=mean((~sign&risk)[...,6:])
    values["false"]=mean((sign&~risk)[...,6:])
    values["polar"]=mean((sign!=risk)[...,6:])
    values["any_miss"]=(~sign[...,6:].any(-1)&risk[...,6:].any(-1)).mean((0,1,3))
    values["any_false"]=(sign[...,6:].any(-1)&~risk[...,6:].any(-1)).mean((0,1,3))
    a=np.stack(list(values.values()),1)
    assert a.shape==(len(OBS),len(values))and np.isfinite(a).all()
    return a,tuple(values)
def test(r,i,out):
    a=dep(tag(r,i))
    d=dict(np.load(a/"sealed.npz"));m=load_control(["fuse"]);ws=weigh()
    orders=[NAMES.index(k)for k in ("pre",*QUERIES)]
    s=sw_sample(r,i);total=0;values=[];trace=[]
    for n,w in enumerate(ws):
        row=[];logs=[]
        for rep in (0,1):
            for sub in (2,4):
                memo={};output=[];beg={};trajectory=[]
                for j,(z,tap)in enumerate(zip(d["actions"][n],d["tap"][n])):
                    t=int(tap);key=(t,z.tobytes())
                    if key not in memo:
                        arm=episode(s,m,w[0],r,i,t,wrap(z),sub=sub,rep=rep)
                        if sub==2:np.testing.assert_array_equal(d["cmd"if t else "origin"][n],arm["cmd"][:25])
                        if j!=1:
                            if t in beg:np.testing.assert_array_equal(arm["cmd"][:30],beg[t])
                            else:beg[t]=arm["cmd"][:30]
                        memo[key]=arm;total+=1
                    output.append(memo[key]["y"]);trajectory.append(memo[key]["trace"][25:])
                row.append(output);logs.append(np.stack([trajectory[u]for u in orders]))
        values.append(row);trace.append(logs)
    y=np.array(values);tr=np.array(trace)
    assert y.shape==(3,4,len(NAMES),40)and tr.shape==(3,4,len(QUERIES)+1,39,49)
    a,fields=metrics(y,tr,d)
    np.savez(out/"actual.npz",y=y,performance=a)
    result(dict(root=r,parent=i,calls=total,metrics=fields))
def close(out):
    vals=[];scores=[];logs=[];diag=[];moves=[];match=[];errors=[];tapped=[]
    for r,i in GRID:
        t=tag(r,i);p=dep("x"+t);q=dep(t)
        with np.load(q/"sealed.npz")as d:
            moves.append(d["actions"]);diag.append(d["metadata"]);match.append(d["paired"])
            errors.append(d["gap"]);tapped.append(d["tap"][:,3])
        with np.load(p/"actual.npz")as a:vals.append(a["y"]);scores.append(a["performance"])
        logs.append(json.loads((p/"result.json").read_text()))
    assert all(v["metrics"]==logs[0]["metrics"]for v in logs)
    y=np.stack(vals);P=np.stack(diag);z=np.stack(moves)
    pairs=[("joint",k)for k in NAMES if k not in ("hold","pre","joint")and not k.startswith("paired")]
    pairs.extend([("paired_new","paired_old"),("paired_joint","paired_blocked")])
    core=[NAMES.index(k)for k in ("previous","wy","short","wide","joint","detached","recurrent")]
    s=tables(out,"policy",y,NAMES,pairs,{"main":core,"all":list(range(1,len(NAMES)))})
    a,b=compare(OBS,np.stack(scores),logs[0]["metrics"],[("joint",k)for k in OBS if k!="joint"])
    export(out/"matched.csv",a);export(out/"matched_pairs.csv",b)
    adjust(out,"c3")
    rows=[]
    for j,k in enumerate(NAMES):
        a=abs(z[:,:,j]).max((2,3));v=s["joint"][:,j];u=s["joint"][:,NAMES.index("previous")]
        rows.append(dict(method=k,active=(a>1.e-10).sum(),mean_mrad=a.mean()*1000.,win=(v&~u).sum(),lost=(~v&u).sum()))
    export(out/"effort.csv",rows)
    export(out/"verification.csv",[dict(mode=k,history=432,bad=int(P[:,:,j,0].sum()),member_bad=int(P[:,:,j,1].sum()),
          coordinate=P[:,:,j,2].max(),primal=P[:,:,j,3].max(),max_condition=P[:,:,j,4].max())for j,k in enumerate(KINDS)])
    result(dict(n=len(y),roots=ROOTS,methods=len(NAMES),calls=sum(t["calls"]for t in logs),logical=len(y)*12*len(NAMES),
        matched=np.sum(match,(0,1)).tolist(),probes=int(np.count_nonzero(tapped)),gap=float(np.max(errors)),
        predictions=len(OBS)*len(QUERIES)*len(y)*12))
def plan():
    q={}
    for r,i in GRID:
        t=tag(r,i)
        q[t]=Task("mx_wjcontrol.py",("lock",r,i),files=F)
        q["x"+t]=Task("mx_wjcontrol.py",("test",r,i),(t,))
    q["summary"]=Task("mx_wjcontrol.py",("summary",),tuple(q))
    return q
if __name__=="__main__":
    out=Path(os.environ["MX_OUT"])
    if sys.argv[1]=="summary":close(out)
    else:dict(lock=lock,test=test)[sys.argv[1]](int(sys.argv[2]),int(sys.argv[3]),out)
