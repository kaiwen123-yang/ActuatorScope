"""Use matched previously frozen policies on new suffix measurements. Extra observations are not systems."""
from mx_wdtrial import TRAIN,system,setup,precommit,gate_model,load
from mx_wdtrial import prior,smaller,inputs,predict,solve,step,tag,ALL,episode,wrap,weigh,sw_sample,load_control
from mx_wgtrial import NAMES as WG
from mx_wjtrial import OPTIONS as WJ
from mx_wgrepeat import LONG,task as oldcode
from mx_flow import DIR,verify,result,dep,Task
from mx_qxscore import scorevals
from dx_contactctl import joint_contact
from mx_zkcontrol import export
from pathlib import Path
import numpy as np,os,sys,json
SIX=(4220031,4220032,4250031,4250032,4260031,4260032)
CASES=tuple((r,i)for r in SIX for i in range(72))
CORE=("hold","wide","original","short","field")
SOURCES=TRAIN+("mx_wgtrial.py","mx_wjtrial.py","mx_wgrepeat.py","mx_wkmore.py",
     DIR/"wgfinal/final/done.json",DIR/"wdtrial/summary/done.json",DIR/"wjtrial/summary/done.json")
def info(r,i):
    key=tag(r,i);suite=r//10000
    if suite==425:
        return DIR/"wgtrial"/key,DIR/"wgtrial"/("v"+key),[WG.index(a)for a in ("hold","wide","hold_read","short","hold_risk")]
    if suite==422:
        return DIR/"wdtrial"/key,DIR/"wdtrial"/("x"+key),[ALL.index(a)for a in ("hold","wide","source","short","joint")]
    assert suite==426
    return DIR/"wjtrial"/key,DIR/"wjtrial"/("x"+key),[WJ.index(a)for a in ("hold","wide","source","short","previous","aligned")]
def locked(r,i):
    left,right,q=info(r,i);a,b=verify(left),verify(right)
    if r//10000==425:
        with np.load(a/"ready.npz")as d:
            assert not d["u"][:,q].any()
            z=d["z"][:,q];t=np.zeros(z.shape[:2],int)
        y=np.load(b/"actual.npz")["y"][:,:,q]
    else:
        with np.load(a/"locked.npz")as d:z=d["actions"][:,q];t=d["tap"][:,q]
        y=np.load(b/"scored.npz")["y"][:,:,q]
    assert not z[:,:,:5].any()and not t[:,0].any()
    return z,t,y
def reproduce(s,m,w,r,i,n,prior_net,B,C,gate,model,z,t):
    flag=precommit(s,m,w,r,i,gate)[0]
    tap=2*int(flag[-1])
    # The 425 comparison is explicitly passive. Flag any case with a hypothetical gate change.
    if r//10000!=425:assert tap==t[2]
    ctx,H,b,c,_=system(s,m,w,r,i,int(t[2]),n,prior_net,B,C)
    wide=solve(ctx,{"G":H[0]},mode="wide")["z"]
    A,d,gap,old=prior(ctx,b,c)
    short=smaller(ctx,old,.36)
    u,_=step(ctx,b,c,A,d,predict(inputs(ctx[-1]),model)[0,0])
    field=smaller(ctx,u,.65)
    err=float(abs(z[1:5]-np.stack((wide,old,short,field))).max())
    assert err<1.e-8
    return max(err,gap),int(tap!=t[2])
def run(r,i,out):
    s=sw_sample(r,i);z,t,orig=locked(r,i)
    m=load_control(["fuse"]);ws=weigh();n=z.shape[1]
    gap=0.;mismatch=0
    if i%9==0:
        m,ws,a,b,c,d=setup()
        gap,mismatch=reproduce(s,m,ws[0][0],r,i,a,b,c,d,gate_model(),load("joint"),z[0],t[0])
    if r//10000==425:
        m0=gate_model()
        mismatch=sum(int(precommit(s,m,w[0],r,i,m0)[0][-1])for w in ws)
    replay=[];calls=0;grids=[]
    for rep in range(0,10):
        if rep==1:continue
        block=[]
        for h,w in enumerate(ws):
            if not rep and h:continue
            for sub in (2,4):
                if not rep and sub==4:continue
                row=[];memo={};starts={}
                for j in range(n):
                    u=z[h,j];tap=int(t[h,j]);key=tap,u.tobytes()
                    if key not in memo:
                        act=episode(s,m,w[0],r,i,tap,wrap(u),sub=sub,rep=rep)
                        if tap in starts:np.testing.assert_array_equal(starts[tap],act["cmd"][:30])
                        else:starts[tap]=act["cmd"][:30]
                        memo[key]=act["y"]
                        if rep:calls+=1
                    row.append(memo[key])
                block.append(row)
        if rep:grids.append(block)
        else:replay.append(abs(np.array(block[0])-orig[0,0]).max())
    assert max(replay)<1.e-8
    y=np.array(grids)
    assert y.shape==(8,6,n,40)and np.isfinite(y).all()
    np.savez(out/"future.npz",y=y)
    result(dict(r=r,i=i,calls=calls,taps=int((t[:,2]>0).sum()),disagreement=mismatch,
        reproduced=int(i%9==0),delta=gap,replayed=n,score=float(max(replay))))
def summary(out):
    records=[]
    for r,i in CASES:
        if (r,i)in LONG:continue
        rec=json.loads((dep(tag(r,i))/"result.json").read_text())
        assert rec["r"]==r and rec["i"]==i;records.append(rec)
    result(dict(n=len(records),reused=len(LONG),logical=(len(records)*5+144)*8*6,
       calls=sum(t["calls"]for t in records),replay=sum(t["replayed"]for t in records),
       checks=sum(t["reproduced"]for t in records),gap=max(t["score"]for t in records),
       delta=max(t["delta"]for t in records),taps=sum(t["taps"]for t in records),
       disagreement=sum(t["disagreement"]for t in records)))
def plan():
    q={}
    for r,i in CASES:
        if (r,i)in LONG:continue
        a,b,_=info(r,i);files=SOURCES+(a/"done.json",b/"done.json")
        q[tag(r,i)]=Task("mx_wkmore.py",(r,i),files=files)
    q["summary"]=Task("mx_wkmore.py",("summary",),tuple(q))
    return q
if __name__=="__main__":
    out=Path(os.environ["MX_OUT"])
    if sys.argv[1]=="summary":summary(out)
    else:run(int(sys.argv[1]),int(sys.argv[2]),out)
