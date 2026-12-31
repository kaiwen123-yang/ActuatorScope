"""Test an explicitly privileged local solution on different exogenous suffix measurements.
This follow-up never changes or reselects the diagnostic directions."""
from mx_worecourse import (R,I,old,Q,P,E,episode,play,verify,DIR,Task,result,dep,export,Path,os,sys,json,np,
                        joint_contact,S)
NAMES=("hold","observed","frozen","fraction","half","free")
BLOCKS=tuple(range(2,66,8))
F=S+("mx_worecourse.py","mx_wosensor.py",DIR/"worecourse/solve/done.json",DIR/"worecourse/summary/done.json")
def run(j,out):
    d,_=old();t=np.load(verify(DIR/"worecourse/solve")/"options.npz")
    selected=t["z"][:,[t["names"].tolist().index(k+"_limited_full")for k in NAMES[2:]]]
    rows=[];calls=0
    for h in range(3):
        s,m,w=episode(h,0,2)
        z=np.concatenate((d["z"][h,[P,Q]],selected[h]))
        u=np.repeat(d["u"][h,Q][None],len(z),0);u[0]=0.
        history=[]
        for k in range(j,j+8):
            sub=[]
            for e in (2,4):
                v=[]
                for q,(a,b)in enumerate(zip(u,z)):
                    y,c=play(s,m,w,R,I,a,b,e,k)
                    if q==1:prefix=c[:30]
                    if q>1:np.testing.assert_array_equal(prefix,c[:30])
                    v.append(y);calls+=1
                sub.append(v)
            history.append(sub)
        rows.append(history)
    a=np.stack(rows).transpose(1,0,2,3,4).reshape(8,6,len(NAMES),40)
    assert np.isfinite(a).all()
    np.savez(out/"trials.npz",y=a)
    result(dict(start=j,calls=calls))
def close(out):
    v=np.concatenate([np.load(dep(str(j))/"trials.npz")["y"]for j in BLOCKS])
    b=v[:,:,:1];ok=joint_contact(v,b)
    rows=[]
    for j,k in enumerate(NAMES):
        d=(v-b)[:,:,j];eff=d[:,:,16:]
        rows.append(dict(method=k,n=64,task=ok["task"][:,:,j].all(1).sum(),joint=ok["joint"][:,:,j].all(1).sum(),
            large=(ok["joint"][:,:,j]&(-d[...,1]>.01)).all(1).sum(),high=ok["over5"][:,:,j].any(1).sum(),
            fifth=(d[:,:,20]>1.e-7).any(1).sum(),other=(np.delete(eff,4,-1)>1.e-7).any((1,2)).sum(),
            fifth_mA=1000.*d[:,:,20].mean(),worst_mA=1000.*d[:,:,20].max(),slide_N=-d[:,:,1].mean(),worst_N=-d[:,:,1].max()))
    export(out/"controls.csv",rows)
    result(dict(oracle=True,n=1,draws=64,methods=len(NAMES),calls=sum(json.loads((dep(str(j))/"result.json").read_text())["calls"]for j in BLOCKS)))
def plan():
    jobs={str(i):Task("mx_wosensor.py",(i,),files=F)for i in BLOCKS}
    jobs["summary"]=Task("mx_wosensor.py",("summary",),tuple(jobs))
    return jobs
if __name__=="__main__":
    out=Path(os.environ["MX_OUT"])
    if sys.argv[1]=="summary":close(out)
    else:run(int(sys.argv[1]),out)
