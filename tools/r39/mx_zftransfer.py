"""Transfer both stronger debugging rules on the new 4160031/32 systems.
No test outcomes enter identification of an axis, scale or preparation."""
import os,sys,json,numpy as np
from pathlib import Path
from mx_zetrial import (EF,ARMS,SYSTEMS,ROOT,tag,load_control,weigh,sw_sample,ensemble,models,collect,
        packet,compute,Bforecast,Cforecast,cdata,proposal,checked,load_B,load_C,inspect,repair,verify_trials,
        wrap,episode,feasible,verify,DIR,dep,Task,export,tables,result,adjust,gate_model,precommit)
STORED=("hold","wide","reduced","expand","J5_65")
EXTRA=("fraction36","repair36","transfer36","smoothed","repair_full")
ALL=STORED+EXTRA
def rebalance(ctx,base,scale):
    v=base*scale
    d=verify_trials(ctx,np.stack([base,v]))
    if not base.any()or not feasible(d[1].max(0)):return base,base,False
    u=v
    for j in range(4):
        z,meta=repair(ctx,u,inspect(ctx,u),(10,),.60)
        if meta["move"]==0.:break
        u=z
    exposure=bool((-d[0,:,1]).min()>.01)
    return v,u,exposure
def prepare(r,i,out):
    s=sw_sample(r,i);m=load_control(["fuse"]);ws=weigh();p=ensemble("joint");prior=models("tangent")
    c=load_C("joint");b=load_B("noresponse");gate=gate_model()
    f=np.load(verify(DIR/"zetrial"/tag(r,i))/"design.npz")
    mv=[];keys=[];exposed=[]
    for j,w in enumerate(ws):
        tap=int(f["tap"][j,ARMS.index("reduced")])
        np.testing.assert_equal(tap,int(precommit(s,m,w[0],r,i,gate)[0][-1])*2)
        a,d=collect(s,m,w[0],r,i,tap)
        np.testing.assert_array_equal(d["cmd"],f["selected"][j])
        ctx=compute(packet(a,d,p),prior)
        x=ctx[-1];G=Bforecast(x,b);C=Cforecast(cdata(x),c)
        prior_rule=checked(ctx,proposal(ctx,G,C,"strict"),G)
        original=f["move"][j,ARMS.index("reduced")]
        small,refined,flag=rebalance(ctx,original,.36)
        _,adapted,_=rebalance(ctx,prior_rule,1.)
        mv.append([small,refined,refined if flag else original,prior_rule,adapted])
        keys.append(tap);exposed.append(flag)
    assert np.isfinite(mv).all()and not np.stack(mv)[...,:5,:].any()
    np.savez(out/"options.npz",z=mv,tap=keys,flag=exposed)
    result(dict(r=r,i=i,names=EXTRA))
def evaluate(r,i,out):
    k=tag(r,i);s=sw_sample(r,i);m=load_control(["fuse"]);ws=weigh()
    keep=np.load(dep(k)/"options.npz")
    old=np.load(verify(DIR/"zetrial"/("act"+k))/"test.npz")["y"][:,:,[ARMS.index(a) for a in STORED]]
    cells=[];n=0
    for j,w in enumerate(ws):
        rows=[]
        for rep in (0,1):
            for sub in (2,4):
                buf={};a=[]
                for z in keep["z"][j]:
                    code=z.tobytes()
                    if code not in buf:
                        buf[code]=episode(s,m,w[0],r,i,int(keep["tap"][j]),wrap(z),sub=sub,rep=rep)["y"];n+=1
                    a.append(buf[code])
                rows.append(a)
        cells.append(rows)
    np.savez(out/"trial.npz",y=np.concatenate([old,np.stack(cells)],2))
    result(dict(r=r,i=i,calls=n,trigger=int(keep["flag"].sum())))
def close(out):
    items=[dep("score"+tag(r,i))for r,i in SYSTEMS]
    stats=[json.loads((p/"result.json").read_text())for p in items]
    y=np.stack([np.load(p/"trial.npz")["y"]for p in items])
    pairs=[("repair36",k)for k in ("fraction36","reduced","J5_65","wide")]+[
        ("transfer36","reduced"),("repair_full","smoothed"),("repair_full","reduced")]
    v=tables(out,"transfer",y,ALL,pairs,{"new":[ALL.index(k)for k in EXTRA]})
    adjust(out,"e3")
    rows=[]
    for j,k in enumerate(ALL):
        for t in np.flatnonzero(v["joint"][:,j]):
            r,i=SYSTEMS[t];gain=y[t,:,:,0,1]-y[t,:,:,j,1]
            rows.append(dict(r=r,i=i,method=k,large=int(v["large"][t,j]),min_N=gain.min()))
    if rows:export(out/"achieved.csv",rows)
    result(dict(roots=ROOT,n=144,calls=sum(q["calls"]for q in stats),
             exposed=sum(q["trigger"]for q in stats),logical=len(EXTRA)*12*144))
def plan():
    jobs={}
    for r,i in SYSTEMS:
        k=tag(r,i);inputs=EF+(DIR/"zetrial"/k/"done.json","mx_zftransfer.py")
        jobs[k]=Task("mx_zftransfer.py",("pre",r,i),files=inputs)
        jobs["score"+k]=Task("mx_zftransfer.py",("play",r,i),(k,),files=(DIR/"zetrial"/("act"+k)/"done.json",))
    jobs["summary"]=Task("mx_zftransfer.py",("report",),tuple(jobs))
    return jobs
if __name__=="__main__":
    op=sys.argv[1];out=Path(os.environ["MX_OUT"])
    if op=="report":close(out)
    else:dict(pre=prepare,play=evaluate)[op](int(sys.argv[2]),int(sys.argv[3]),out)
