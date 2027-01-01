"""Commit all competing plans before opening the scoring tail. Only the prefix replay owns the device."""
from mx_udbase import POP,tag,DIR,verify,dep,Task,result,np,os,sys,json,Path,TOP,sw_sample,plant
from mx_ucnet import UF,receipts,bank as corrections
from mx_vbfit import models as sensors
from vd_live import update
from zk_io import controller,init_world,load_control,weigh
from ue_budget import *
from qx_stats import export
from mx_ubbranch import TYPES
LABELS=(*TYPES,"single","double")
FUE=tuple(dict.fromkeys(UF+("ue_budget.py","mx_ueplan.py","mx_udbase.py","vd_live.py","dx_phase.py","vb_signal.py","zk_io.py",
     TOP/"experiments/r39/ue_control.md",TOP/"experiments/r39/ue_lock.md",DIR/"udbase/summary/done.json",DIR/"ucnet/summary/done.json",*receipts())))
def setup_models():
    return load_control(["fuse"]),weigh(),sensors("paired"),{k:corrections(k)for k in ("mixed","selected","extended")}
def assemble(s,r,i,b,h,rep,den,cache=None):
    m,w,net,maps=b;w=w[h][0]
    a=controller(s,m,w,geometry=False);obj=init_world(s,r,i,den,rep)
    wire=[];x=[];packets=[];tape=np.zeros((64,6))
    try:
        for k in range(33):
            y=obj.sensed(k);packets.append(y.copy())
            if not k:a.start_step(y,s[0]["d"]["m0"],s[3])
            cmd=a.step(k,y)[0];x.append(sense(a,k,y,cmd));wire.append(cmd)
            if k==24:
                if cache is None:tape[25:]=update(a,x,wire,k,{"paired":net},"paired",tape[25:],True,2)[0]
                else:
                    np.testing.assert_array_equal(cache[0],np.stack(x))
                    tape[25:]=cache[1]
            if k<32:
                if tape[k+1].any():amend(a,cmd,tape[k+1])
                obj.advance(k,cmd)
        # No sample later than k=32 is requested.
    finally:obj.reset_parameters()
    prefix=(np.stack(x[:25]),tape[25:].copy())
    return plan_context(s,m,w,net,maps,a,wire,packets,x,tape),prefix
def plan_context(s,m,w,net,maps,a,wire,packets,x,tape):
    old=tape[33:];W,_,v=record(a,x,net,old)
    ledger=ledgers(s,m,w,wire,packets,x,tape,net)
    past=ledger["past"]
    make=lambda:observer(s,m,w,packets,wire)
    u0,y0=virtual(make(),v,old)
    goal=a.ref["request"];anchor=compressed(y0,goal,past)
    # Retain the old rolling trajectory with its original packet-based peak as comparator.
    prior=np.r_[max(abs(t[53])for t in x),np.max(abs(np.stack(x)[:,35:41]),0),np.max(abs(np.stack(x)[:,60:66]),0)]
    menu,stats=candidates2(a.geom,W,prior,old,ledger,anchor)
    P=[];U=[];H=[];Z=[];V=[];labels=[]
    for j,(role,z,_) in enumerate(menu):
        us,y=virtual(make(),v,z)if j else (u0,y0)
        low=[simulate(q,z,trace=True)for q in W]
        P.append([cost(t,prior)[0][:30]for t in low]);U.append([t["history"][::50,6:12]for t in low])
        H.append(compressed(y,goal,past));Z.append(z);V.append(us);labels.append(role)
    z,high,pred,uv,usim=map(np.stack,(Z,H,P,V,U))
    pick,review=select(ledger,z,high,pred,uv,usim,x[-1],v,maps,labels)
    chosen=z[pick]
    assert not (chosen[:,:5]-old[None,:5]).any()and abs(chosen).max()<CAP+1.e-9
    lim,negative,peaks=limits(ledger,anchor,True)
    return dict(wire=np.stack(wire),prefix=tape[:33],moves=chosen,role=np.array([LABELS.index(labels[k])for k in pick]),
        count=len(menu),estimated=high[pick],review=review,old=anchor,limit=lim,natural=ledger["natural"],past=past,used=ledger["used"],free=ledger["free"],
        remaining=(ledger["natural"][6:18]**2*31+ledger["free"]-ledger["used"]),stats=stats,signal=ledger["signal"])
def run(r,i,views=3,reps=2,density=(2,4)):
    b=setup_models();s=sw_sample(r,i);x=[]
    for h in range(views):
        cache={}
        for rep in range(reps):
            for den in density:
                t,cache[den]=assemble(s,r,i,b,h,rep,den,cache.get(den));x.append(t)
    plant.robot.cache_clear()
    q={k:np.stack([v[k]for v in x])for k in x[0]}
    assert all(np.isfinite(t).all()for t in q.values())
    return q
def plan():
    q={tag(r,i):Task("mx_ueplan.py",(r,i),files=FUE)for r,i in POP}
    q["summary"]=Task("mx_ueplan.py",("summary",),tuple(q));return q
def join(out):
    a=[dict(np.load(dep(tag(r,i))/"plan.npz"))for r,i in POP];p={k:np.stack([v[k]for v in a])for k in a[0]}
    rows=[]
    for j,k in enumerate(NAMES):
        d=p["role"][:,:,j];q=dict(method=k,conditions=d.size,parents=len(d),active=int((d>0).sum()),changed_parents=int((d>0).any(1).sum()))
        rows.append(dict(q,**{name:int((d==l).sum())for l,name in enumerate(LABELS)}))
    export(out/"decisions.csv",rows)
    details=[]
    for j in range(12):
        q=p["remaining"][:,:,j]
        details.append(dict(item=("I"if j<6 else"T")+str(1+j%6),negative=int((q<0).sum()),
            frozen=int((p["past"][:,:,1+j]>p["natural"][:,:,18+j]+1.e-7).sum()),
            tighter_rms=int((p["limit"][:,:,6+j]<p["old"][:,:,6+j]-1.e-7).sum()),
            tighter_peak=int((p["limit"][:,:,18+j]<p["old"][:,:,18+j]-1.e-7).sum())))
    export(out/"budget.csv",details)
    result(dict(n=len(a),attempts=int(p["count"].sum()),solves=int(p["stats"].size),converged=int(p["stats"].sum()),
       negative=int((p["remaining"]<0).any(2).sum()),frozen=int((p["past"][:,:,1:]>p["natural"][:,:,18:]+1.e-7).any(2).sum()),
       shift=float(p["signal"].mean()),methods=NAMES))
if __name__=="__main__":
    out=Path(os.environ["MX_OUT"])
    if sys.argv[1]=="summary":join(out)
    else:
        r,i=map(int,sys.argv[1:]);d=run(r,i);np.savez(out/"plan.npz",**d)
        result(dict(r=r,i=i,groups=len(d["count"]),candidates=int(d["count"].sum())))
