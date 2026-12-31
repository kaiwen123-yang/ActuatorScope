"""Previously used development cases. Keep the same planned trajectory and change only the feedback law."""
from wt_feedback import (CAUSAL,ORACLE,LABELS,item,forecast,actor,privileged,SOURCES,POP,BASE,N,label,
                tag,load_control,weigh,sw_sample,np,plant,packseq,DIR,verify,Path)
from mx_flow import Task,result,dep
from mx_qxscore import tables
from mx_zkcontrol import adjust
from qx_stats import export
import os,sys,json
F=SOURCES+("mx_wtdual.py","dx_phase.py","of_policy.py",DIR/"wutrial/summary/done.json")
def condition(r,i,s,m,w,h,t,b,d,old,methods=None):
    z=d["z"][h];U=d["U"][h];H=d["H"][h]
    empty=(z*0.,U[0]*0.,H[0]*0.,0.)
    base,u,_,_,packets=actor(s,m,w,r,i,b,t,empty,"old")
    orig,cmd,_,_,heard=actor(s,m,w,r,i,b,t,forecast(d,h,"old"),"old")
    j=2*t+b//2-1
    gap=max(abs(base-old[h,j,0]).max(),abs(orig-old[h,j,BASE.index("primary")]).max())
    assert gap<1.e-8 and np.array_equal(cmd[:30],u[:30])
    methods=LABELS if methods is None else methods
    ys=[base];drift=[];count=2;clips=[];act=[]
    rms=lambda x:float(np.sqrt((x*x).mean()))
    def monitor(command,ref,observed,delta):
        du=command[25:]-u[25:];actual=observed[25:]-packets[25:]
        err=du-U[1];zero=ref[25:]-u[25:]
        dx=actual-H[1]
        return np.array([rms(du),rms(err),rms(zero),rms(dx[:,:6]),rms(dx[:,6:]),
              rms(cmd[25:]-command[25:]),abs(delta).max(),rms(delta)])
    for k in methods[1:]:
        oracle=k in ORACLE
        if k=="old"or not z.any():
            q,v,f0,step,obs=orig,cmd,cmd,z*0.,heard
        elif oracle:
            q,v=privileged(s,m,w,r,i,b,t,u,U[ORACLE.index(k)])
            count+=1
        else:
            q,v,f0,step,obs=actor(s,m,w,r,i,b,t,forecast(d,h,k),k)
            count+=1
        np.testing.assert_array_equal(v[:30],u[:30])
        if not oracle:
            drift.append(monitor(v,f0,obs,step))
        ys.append(q);clips.append(q[10]);act.append(float(abs(v-cmd).max()))
    assert np.isfinite(ys).all()
    return dict(y=np.stack(ys),gap=gap,calls=count,tracking=np.stack(drift),clips=np.array(clips),changes=np.array(act))
def work(r,i,out):
    s=sw_sample(r,i);m=load_control(["fuse"]);ws=weigh();d=item(r,i)
    old=np.load(verify(DIR/"wutrial"/("x"+tag(r,i)))/"scored.npz")["y"]
    data=packseq([packseq([condition(r,i,s,m,w[0],h,t,b,d,old)for t in (0,1)for b in (2,4)])
                  for h,w in enumerate(ws)])
    assert data["y"].shape==(3,4,len(LABELS),40)
    np.savez(out/"trace.npz",**data)
    result(dict(root=r,parent=i,calls=int(data["calls"].sum()),gap=float(data["gap"].max())))
def close(out):
    data=packseq([dict(np.load(dep(tag(r,i))/"trace.npz"))for r,i in POP])
    pair=[("joint",v)for v in CAUSAL if v!="joint"]+[(v,"old")for v in ORACLE]
    y=data["y"];index=LABELS.index
    assert y.shape==(144,3,4,len(LABELS),40)
    s=tables(out,"correction",y,LABELS,pair,{"policies":[index(k)for k in CAUSAL],
        "diagnostics":[index(k)for k in ORACLE]})
    adjust(out,"f3")
    rows=[];diffs=[];rng=np.random.default_rng(64915)
    W=np.hstack([rng.multinomial(72,np.full(72,1./72),size=16000)for _ in range(2)])/144.
    P=data["tracking"];assert P.shape==(144,3,4,len(CAUSAL),8)
    T=P.mean((1,2))*np.array([1.e6,1.e6,1.e6,1.e6,1.e3,1.e6,1.e6,1.e6])
    names=("wire_urad","prediction_urad","neutral_urad","packet_urad","packet_mA","from_live_urad","additional_max_urad","additional_rms_urad")
    for j,k in enumerate(CAUSAL):
        a=s["joint"][:,index(k)];b=s["joint"][:,index("old")]
        rows.append(dict(method=k,n=len(T),executions=len(T)*12,wins=(a&~b).sum(),lost=(b&~a).sum(),
           clips=data["clips"][:,:,:,j].sum(),different=(data["changes"][:,:,:,j]>1.e-10).sum(),
           **dict(zip(names,T[:,j].mean(0)))))
        if k=="joint":continue
        d=T[:,CAUSAL.index("joint")]-T[:,j]
        for h,label0 in enumerate(names):
            l,u=np.quantile(W@d[:,h],[.025,.975])
            diffs.append(dict(reference=k,metric=label0,delta=d[:,h].mean(),low=l,high=u,
                       decreased=(d[:,h]<-1.e-8).sum(),increased=(d[:,h]>1.e-8).sum()))
    export(out/"tracking.csv",rows);export(out/"tracking_pairs.csv",diffs)
    result(dict(n=len(y),methods=len(LABELS),policies=len(CAUSAL),logical=int(np.prod(y.shape[:-1])),
       calls=int(data["calls"].sum()),neutral_rechecks=144*12,old_rechecks=144*12,gap=data["gap"].max(),
       limit_urad=float(P[...,6].max()*1.e6)))
def plan():
    q={}
    for ix,(r,i)in enumerate(POP):
        refs=(DIR/"wtroutes"/label(ix//N*N)/"done.json",DIR/"wutrial"/("x"+tag(r,i))/"done.json")
        q[tag(r,i)]=Task("mx_wtdual.py",(r,i),files=F+refs)
    q["summary"]=Task("mx_wtdual.py",("summary",),tuple(q))
    return q
if __name__=="__main__":
    out=Path(os.environ["MX_OUT"])
    if sys.argv[1]=="summary":close(out)
    else:work(int(sys.argv[1]),int(sys.argv[2]),out)
