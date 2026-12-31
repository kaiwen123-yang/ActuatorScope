"""Finite telemetry change on the pre-existing 96 systems. No selection or controller update."""
from mx_yyfinite import *
from mx_yaports import F
SIZE=4
RATIO=np.array([1.,.65,.36,.15,.01])
TAG=("zero","estimate","physics","measured03","measured30","direction1","direction2","other")
def inputs(i):
    r,j,s,cmd,hold,values=prepare("dev",i)
    with np.load(verify(DIR/"yyfinite"/("d"+str(i//12*12)))/"actions.npz")as b:
        alpha=b["alpha"][i%12,:,1,1,0];truth=b["delta"][i%12,:,:,1,1]
    with np.load(verify(DIR/"ybpredict/joint")/"dev.npz")as b:B=b["W"][i,:,:,49:].astype(float)
    with np.load(verify(DIR/"yadirect"/key("dev",i//12*12))/"observed.npz")as b:P=b["K"][i%12,:,:,49:].astype(float)
    with np.load(verify(DIR/"yaports"/key("dev",i//4*4))/"response.npz")as b:
        W=b["W"][i%4,...,49:].astype(float);cl=b["clips"][i%4]
    return r,j,s,cmd,hold,values,alpha,truth,B,P,W,cl
def member(i):
    r,j,s,cmd,hold,values,A,truth,B,P,W,cl=inputs(i);checks=[];scores=[];hits=[]
    for h,arm in enumerate(keys(j)):
        env=init_world(s,r,arm,2,0);goal=s[0]["ref"]["request"];base=s[0]["ref"]["q"]
        x=A[h];z=(x@T.T).reshape(39,6);levels=[];found=[]
        try:
            t=np.vstack([env.advance(k,c)for k,c in enumerate(cmd[h])]);st=env.o.state()
            early=readings(t,goal[:1250],cmd[h])
            assert not env.c.get("dynamic",False)
            for b in (0,1):
                q=hold[h,b,:,43:49]
                def play(k):
                    tr=[];hits=0;prev=cmd[h,-1]
                    for a in q+k*z:
                        prev,hit=clip_command(a,prev,base);tr.append(prev);hits+=int(hit)
                    v=np.stack(tr);env.o.restore(st)
                    y=env.o.step(np.repeat(v,50,axis=0),env.c["env"][1250:3200])
                    X=readings(y,goal[1250:3200],v)
                    return X[:,49:],cost(X,early,y[1650:,50].max()),hits
                L,y,_=play(0.);checks.append(abs(y-values[h,b]).max())
                tangents=[(play(e)[0]-play(-e)[0])/(2*e)for e in (.0001,.001)]
                direct=[B[h]@x,P[h]@x,*np.einsum("khtc,h->ktc",W[h,b],x),*tangents]
                response=[];flags=[]
                for index,u in enumerate(RATIO):
                    actual,target,n=play(u)
                    if index<4:checks.append(abs(target-y-truth[h,b,index,:30]).max())
                    response.append(np.stack([actual-L,*[u*g for g in direct]]))
                    flags.append(n)
                levels.append(response);found.append(flags)
        finally:env.reset_parameters()
        Y=np.array(levels);true=Y[:,:,:1]
        predictions=np.concatenate((np.zeros_like(true),Y[:,:,1:],true[::-1]),axis=2)
        diff=predictions-true
        assert diff.shape==(2,5,len(TAG),39,12)and np.isfinite(diff).all()
        assert abs(diff[:,:,:,:6]).max()<1.e-8
        scores.append(np.mean(diff[:,:,:,6:].reshape(2,5,len(TAG),33,2,6)**2,(3,5)))
        hits.append(found)
    plant.robot.cache_clear();gap=max(checks)
    assert gap<1.e-7,gap
    return np.stack(scores),np.array(hits),np.array(cl).sum(),np.linalg.norm(A,axis=1).min(),gap
def plan():
    files=(*F,"mx_yyfinite.py","mx_yxauthority.py","yc_solve.py","mx_core.py",TOP/"experiments/r39/yy_wire.md",
         DIR/"yyfinite/summary/done.json",DIR/"ybpredict/joint/done.json",DIR/"yytransfer/summary/done.json")
    q={}
    for i in range(0,96,SIZE):
        k=i//12*12
        f=tuple(dict.fromkeys((*files,*__import__("mx_yyfinite").plan()["d"+str(k)].files,DIR/"yyfinite"/("d"+str(k))/"done.json")))
        q["p"+str(i)]=Task("mx_yywire.py",(i,),files=f)
    q["summary"]=Task("mx_yywire.py",("summary",),tuple(q));return q
def report(out):
    data=[dict(np.load(dep("p"+str(i))/"readings.npz"))for i in range(0,96,SIZE)]
    a={k:np.concatenate([d[k]for d in data])for k in data[0]};e=a["e"]
    assert e.shape==(96,2,2,5,len(TAG),2)
    rows=[];I=np.arange(96)
    for group,idx in (("all",I),("novel",I[I%4>=2]),("known",I[I%4<2]),("selected",[45]),
              ("clean",I[(a["activity"]>1.e-12)&(a["clip"]==0)&(a["hit"].sum((1,2,3))==0)])):
        assert len(idx)
        for z,amp in enumerate(RATIO):
            for q,(label,unit) in enumerate((("urad",1.e6),("mA",1.e3))):
                p=e[idx,:,:,z,:,q]
                rms=np.sqrt(p.mean((1,2)))*unit
                for j,k in enumerate(TAG):
                    v=rms[:,j]
                    rows.append(dict(group=group,factor=amp,unit=label,method=k,n=len(v),
                      mse=float(p[...,j].mean()*unit**2),average=v.mean(),median=np.median(v),p90=np.quantile(v,.9),
                      lower=int((v<rms[:,1]).sum()),higher=int((v>rms[:,1]).sum())))
    export(out/"errors.csv",rows)
    result(dict(n=len(e),directions=192,cases=384,rollouts=3840,gap=float(a["gap"].max()),
       inactive=int((a["activity"]<=1.e-12).sum()),limited=int((a["hit"].sum((1,2,3))>0).sum()),
       probes=int((a["clip"]>0).sum()),rows=len(rows)))
if __name__=="__main__":
    out=Path(os.environ["MX_OUT"])
    if sys.argv[1]=="summary":report(out)
    else:
        i=int(sys.argv[1]);v=[member(k)for k in range(i,i+SIZE)]
        np.savez(out/"readings.npz",**{k:np.array(a)for k,a in zip(("e","hit","clip","activity","gap"),zip(*v))})
        result(dict(first=i,n=SIZE,gap=max(b[-1]for b in v)))
