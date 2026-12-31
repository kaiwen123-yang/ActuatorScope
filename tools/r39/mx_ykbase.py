"""Both integration densities prepare a plan using the actual prefix for that density."""
from mx_ycscene import (SOURCE,FIELDS,REFS,DIR,verify,dep,result,export,Task,Path,np,os,json,sys,TOP,
    sw_sample,packseq,tag,plant,load_all,prior_refs,info,sensing,matrix,request)
from zh_bank import anchored,Bforecast,Cforecast,cdata
from zk_io import state,controller,init_world
from mx_yjdata import packet
from zp_move import record
ROOTS=(4450031,4450032)
POP=tuple((r,i)for r in ROOTS for i in range(72))
DENS=(2,4)
F=SOURCE+("mx_yjdata.py","mx_ycscene.py","mx_ykbase.py","zh_bank.py","zp_move.py","zk_io.py","ze_expand.py",
      TOP/"experiments/r39/yk_timing.md",TOP/"experiments/r39/yj_protocol.md",DIR/"ycscene/summary/done.json")
def collect(s,m,w,r,i,den):
    a=controller(s,m,w);env=init_world(s,r,i,den)
    commands=[];samples=[]
    try:
        for k in range(25):
            p=env.sensed(k)
            if k==0:a.start_step(p,s[0]["d"]["m0"],s[3])
            u=a.step(k,p)[0]
            commands.append(u);samples.append(p)
            if k<24:env.advance(k,u)
    finally:env.reset_parameters()
    return a,state(a,samples,commands)
def prepare(s,r,i,den,m,w,n,prior,B,C,gate,model):
    a,d=collect(s,m,w,r,i,den)
    decision,value=request(d,gate)
    ctx,H=anchored(a,d,n,prior);x=ctx[-1];world=ctx[0][0]
    b=Bforecast(x,B);c=Cforecast(cdata(x),C)
    z,error,ok=prior_refs(ctx,H,b,c,model)
    X,K,G,Y=info(world,x)
    M=sensing(world);alt=[info(q["v"],x,False)for q in ctx[1][1:]]
    gap=max(error,abs(X[:,:49]-x["integrated"]).max(),abs(Y-x["base"][0]).max(),
           abs(M@matrix()[:,12:]-K[:,49:]).max())
    assert gap<1.e-7
    seen=[]
    for rep in (0,1):
        u,p=packet(s,m,w,r,i,0,den,rep)
        np.testing.assert_array_equal(d["cmd"],u[:25])
        np.testing.assert_array_equal(d["meas"],p[:25])
        seen.append(np.column_stack((u[25:],p[25:])))
    return dict(**{k:x[k]for k in FIELDS},X=X,K=K.astype("f"),raw=M.astype("f"),cmd=d["cmd"],
       DG=np.stack([G,*alt]),arrivals=np.stack(seen),decision=decision,references=z,valid=ok,gap=gap)
def generate(r,i,models):
    m,weights,*rest=models;s=sw_sample(r,i)
    levels=[]
    for den in DENS:
        levels.append(packseq([prepare(s,r,i,den,m,w[0],*rest)for w in weights]))
    plant.robot.cache_clear();return packseq(levels)
def history(r,i,keys=None):
    with np.load(verify(DIR/"ykbase"/tag(r,i))/"legal.npz")as f:return {k:f[k]for k in (f.files if keys is None else keys)}
def plan():
    q={tag(r,i):Task("mx_ykbase.py",(r,i),files=F)for r,i in POP}
    q["summary"]=Task("mx_ykbase.py",("summary",),tuple(q));return q
if __name__=="__main__":
    out=Path(os.environ["MX_OUT"])
    if sys.argv[1]=="summary":
        q=[json.loads((dep(tag(r,i))/"result.json").read_text())for r,i in POP]
        export(out/"checks.csv",q)
        result(dict(roots=ROOTS,n=len(POP),prefixes=6*len(POP),arrivals=12*len(POP),gap=max(v["gap"]for v in q),
          density=max(v["density"]for v in q),older=sum(v["suggested"]for v in q),valid=sum(v["valid"]for v in q)))
    else:
        r,i=map(int,sys.argv[1:]);x=generate(r,i,load_all())
        np.savez(out/"legal.npz",**x)
        result(dict(root=r,i=i,density=float(abs(x["cmd"][1]-x["cmd"][0]).max()),gap=x["gap"].max(),
          suggested=int(x["decision"][:,:,-1].sum()),valid=int(x["valid"].sum())))
