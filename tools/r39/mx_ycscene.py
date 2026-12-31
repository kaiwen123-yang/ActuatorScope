"""Lock histories, actuator tangents and older reference controls before any scoring on 441."""
from mx_wdtrial import (system,precommit,gate_model,request,load as wa,inputs,predict,prior,step,nominal,old,
   setup,packseq,tag,tables,adjust,export,matched,solve,smaller,sw_sample,score,feasible,TRAIN,plant)
from mx_yadirect import sensing
from ya_kin import info
from mx_ybbank import SRC,DIR,verify,dep,Task,TOP,Path,result,os,np,json,sys
from zs_basis import matrix
ROOTS=(4410031,4410032)
POP=tuple((r,i)for r in ROOTS for i in range(72))
ARMS=(0,2,3)
REFS=("hold","wide","short","fraction","wa")
FIELDS=("h","aux","q","scale","ref","corrected","past","base","response","integrated")
SOURCE=tuple(dict.fromkeys(SRC+TRAIN+("mx_ycscene.py","mx_wdtrial.py","mx_yadirect.py","ya_kin.py","zp_move.py",
       TOP/"experiments/r39/yc_protocol.md",DIR/"wdtrial/summary/done.json")))
def task(r,i,t):return "u"+str(t)+"_"+tag(r,i)
def prior_refs(ctx,H,b,c,model):
    A,d,gap,v=prior(ctx,b,c)
    wide=solve(ctx,{"G":H[0]},mode="wide")["z"]
    q=predict(inputs(ctx[-1]),model)[0,0]
    joint,proof=step(ctx,b,c,A,d,q)
    z=np.stack([np.zeros_like(wide),wide,smaller(ctx,v,.36),smaller(ctx,v,.65),smaller(ctx,joint,.65)])
    assert not z[:,:5].any() and abs(z).max()<=.00375001
    return z,gap,int(proof["valid"])
def scene(s,m,w,r,i,t,n,read,B,C,gate,model):
    take,price,h=precommit(s,m,w,r,i,gate)
    ctx,H,b,c,obs=system(s,m,w,r,i,t,n,read,B,C)
    np.testing.assert_array_equal(take,request(obs,gate)[0])
    x=ctx[-1];world=ctx[0][0]
    X,K,G,Y=info(world,x)
    extra=[info(z["v"],x,False)for z in ctx[1][1:]]
    M=sensing(world)
    gap=max(abs(Y-x["base"][0]).max(),abs(M@matrix()[:,12:]-K[:,49:]).max(),abs(X[:,:49]-x["integrated"]).max())
    assert gap<1.e-7
    z,error,ok=prior_refs(ctx,H,b,c,model)
    return dict(cmd=obs["cmd"],references=z,values=price,choice=take,features=h,error=max(gap,error),valid=ok,
        X=X,K=K.astype("f"),DG=np.stack((G,*extra)),raw=M.astype("f"),**{k:x[k]for k in FIELDS})
def load_all():return (*setup(),gate_model(),wa("joint"))
def batch(r,i,t,allmodels):
    m,weights,*rest=allmodels
    s=sw_sample(r,i)
    z=packseq([scene(s,m,w[0],r,i,t,*rest)for w in weights])
    plant.robot.cache_clear()
    assert all(np.isfinite(x).all()for x in z.values())
    return z
def plan():
    jobs={task(r,i,t):Task("mx_ycscene.py",(r,i,t),files=SOURCE)for t in ARMS for r,i in POP}
    jobs["summary"]=Task("mx_ycscene.py",("summary",),tuple(jobs))
    return jobs
if __name__=="__main__":
    out=Path(os.environ["MX_OUT"])
    if sys.argv[1]=="summary":
        rows=[]
        for r,i in POP:
            a=[dict(np.load(dep(task(r,i,t))/"causal.npz"))for t in ARMS]
            for b in a[1:]:
                for v in ("choice","values","features"):np.testing.assert_array_equal(a[0][v],b[v])
                np.testing.assert_array_equal(a[0]["cmd"][:,:20],b["cmd"][:,:20])
            rows.append(dict(root=r,i=i,valid=sum(int(b["valid"].sum())for b in a),gate=int(a[0]["choice"][:,-1].sum()),
                     error=max(float(b["error"].max())for b in a)))
        export(out/"checks.csv",rows)
        result(dict(n=len(rows),histories=len(rows)*len(ARMS)*3,gate=sum(v["gate"]for v in rows),
             valid=sum(v["valid"]for v in rows),gap=max(v["error"]for v in rows)))
    else:
        r,i,t=map(int,sys.argv[1:]);z=batch(r,i,t,load_all())
        np.savez(out/"causal.npz",**z)
        result(dict(root=r,i=i,t=t,error=float(z["error"].max()),valid=int(z["valid"].sum())))
