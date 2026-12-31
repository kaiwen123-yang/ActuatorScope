"""Reprice a physical information intervention under the actual new downstream policy.
Recompute upper plans on the four frozen ZR histories, then pair their full outcomes with ZR holds."""
import numpy as np,os,sys,json
from pathlib import Path
from mx_flow import DIR,verify,Task,dep,result
from mx_zrearly import GROUP,parent,batches,N
from mx_zrlate import LF
from zr_mask import prefix,blind
from zr_gate import fit,decide,contrasts
from zx_joint import (FILES,packet,compute,load_B,load_C,Bforecast,Cforecast,cdata,checked,proposal,request)
from zp_move import (collect,models,load_control,weigh,plant,sw_sample,ensemble,TAPS,episode,wrap)
from dx_contactctl import joint_contact
from qx_stats import export
PX=FILES+LF+("mx_zxprice.py","qx_stats.py")
def one(a,d,posterior,prior,model,planner):
    ctx=compute(packet(a,d,posterior),prior)
    x=ctx[-1]
    b=Bforecast(x,model);c=Cforecast(cdata(x),planner)
    u=proposal(ctx,b,c,"strict")
    return checked(ctx,u,b)
def plan_batch(part,j,out):
    m=load_control(["fuse"]);w=weigh()[0][0];posterior=ensemble("joint");prior=models("tangent")
    model=load_B("coupled");planner=load_C("joint")
    r=GROUP[part][0];moves=[]
    old=verify(DIR/"zrlate"/("pre"+part+str(j)))
    z=dict(np.load(old/"sealed.npz"))
    for v in range(j,j+N):
        i=parent(part,v);s=sw_sample(r,i);arms=[]
        for tap in TAPS:
            shadow=blind(*prefix(s,m,w,r,i,tap));actual=collect(s,m,w,r,i,tap)
            for _,d in (shadow,actual):
                k=np.column_stack([d["per"][:19].reshape(19,-1),d["obs"][:19],d["memory"][:19]])
                np.testing.assert_array_equal(k.astype("f"),z["h"][v-j])
                np.testing.assert_array_equal(d["diag"][:7],z["aux"][v-j])
            np.testing.assert_array_equal(actual[1]["cmd"],z["cmd"][v-j,tap//2])
            arms.append([one(a,d,posterior,prior,model,planner)for a,d in (shadow,actual)])
        moves.append(arms);plant.robot.cache_clear()
    moves=np.stack(moves)
    assert np.isfinite(moves).all()and not moves[...,:5,:].any()
    np.savez(out/"actions.npz",z=moves)
    result(dict(part=part,n=N,edited=int((abs(moves).max((-1,-2))>0).sum())))
def play(part,j,out):
    z=np.load(dep("pre"+part+str(j))/"actions.npz")["z"]
    old=verify(DIR/"zrlate"/(part+str(j)))
    ref=np.load(old/"truth.npz")["y"][...,:1,:];assert ref.shape==(N,2,2,2,1,40)
    m=load_control(["fuse"]);w=weigh()[0][0];r=GROUP[part][0]
    y=np.repeat(ref,2,axis=-2);calls=0
    for h in range(N):
        i=parent(part,h+j);s=sw_sample(r,i)
        for b,tap in enumerate(TAPS):
            for rep in (0,1):
                known={}
                for jx in (0,1):
                    u=z[h,b,jx]
                    if not u.any():continue
                    k=u.tobytes()
                    if k not in known:
                        known[k]=episode(s,m,w,r,i,tap,wrap(u),rep=rep)["y"];calls+=1
                    y[h,b,rep,jx,1]=known[k]
        plant.robot.cache_clear()
    assert np.isfinite(y).all()
    np.savez(out/"y.npz",y=y)
    result(dict(part=part,n=N,calls=calls))
def collect_arm(part):
    rows=[]
    for v in batches(part):
        with np.load(verify(DIR/"zrlate"/("pre"+v))/"sealed.npz")as f:
            d={k:f[k]for k in ("h","aux","mu")}
        d.update(gain=np.load(verify(DIR/"zrlate"/v)/"truth.npz")["gain"],
           y=np.load(dep(v)/"y.npz")["y"])
        rows.append(d)
    return {k:np.concatenate([d[k]for d in rows])for k in rows[0]}
def learn(out):
    x,t=collect_arm("fit"),collect_arm("tune")
    # The two-slot interface uses index 0 for a hold and index 1 for the newly measured controller.
    f,scores=fit(x,t,"rank")
    np.savez(out/"price.npz",**f)
    # The diagnostic decisions are sealed from the 19 packets. No outcomes or classes enter the fit.
    flags=[]
    for k in batches("dev"):
        with np.load(verify(DIR/"zrlate"/("pre"+k))/"sealed.npz")as a:
            flags.append(decide(f,a["h"],a["aux"])[0])
    d=np.concatenate(flags)
    np.savez(out/"options.npz",flags=d)
    result(dict(nfit=432,ncal=96,dev=len(d),positive=d.sum(0).tolist(),scores=scores,linear=bool(f["linear"]),
                 reg=f["reg"],policy="full_joint"))
def close(out):
    p=dep("learn");d=collect_arm("dev")
    a=np.load(p/"options.npz")["flags"]
    np.testing.assert_array_equal(a,decide(dict(np.load(p/"price.npz")),d["h"],d["aux"])[0])
    r=contrasts(d,"rank");n=len(r);y=d["y"];idx=np.arange(n)
    b=y[:,0,:,0,0];rows=[]
    weights=np.random.default_rng(54671).multinomial(n,np.full(n,1./n),size=16000)/n
    for j,name in enumerate(("natural","pulse","tracking","info","guard")):
        use=a[:,j].astype(int);u=y[idx,use,:,:,1]
        for read in (0,1):
            q=u[:,:,read];status=joint_contact(q,b);gain=b-q
            metrics=dict(rule=name,n=n,read=read,probes=int(use.sum()),full_N=gain[...,0].mean(),slide_N=gain[...,1].mean(),
                task=int(status["task"].all(1).sum()),joint=int(status["joint"].all(1).sum()),
                large=int((status["joint"]&(gain[...,1]>.01)).all(1).sum()),over5=int(status["over5"].any(1).sum()))
            for t,key in enumerate(("net","net_slide","extra","extra_slide","gain_mae")):
                values=r[:,t]*use;lo,hi=np.quantile(weights@values,[.025,.975])
                metrics[key]=values.mean()if read else ""
                metrics[key+"_lo"]=lo if read else "";metrics[key+"_hi"]=hi if read else ""
            rows.append(metrics)
    calls=sum(json.loads((dep(k)/"result.json").read_text())["calls"]for part in GROUP for k in batches(part))
    export(out/"charges.csv",rows)
    result(dict(n=624,dev=n,calls=calls,logical=624*8,reused_baselines=624*4))
def plan():
    jobs={}
    for k,(_,n)in GROUP.items():
        for j in range(0,n,N):
            u=k+str(j);f=PX+(DIR/"zrlate"/u/"done.json",DIR/"zrlate"/("pre"+u)/"done.json")
            jobs["pre"+u]=Task("mx_zxprice.py",("seal",k,j),files=f)
            # Diagnostic execution is postponed until pricing and its choices are signed.
            if k!="dev":jobs[u]=Task("mx_zxprice.py",("play",k,j),("pre"+u,))
    jobs["learn"]=Task("mx_zxprice.py",("learn",),tuple(jobs))
    for j in range(0,GROUP["dev"][1],N):
        k="dev"+str(j)
        jobs[k]=Task("mx_zxprice.py",("play","dev",j),("pre"+k,"learn"))
    jobs["summary"]=Task("mx_zxprice.py",("report",),tuple(jobs))
    return jobs
if __name__=="__main__":
    op=sys.argv[1];out=Path(os.environ["MX_OUT"])
    if op in ("learn","report"):dict(learn=learn,report=close)[op](out)
    else:dict(seal=plan_batch,play=play)[op](sys.argv[2],int(sys.argv[3]),out)
