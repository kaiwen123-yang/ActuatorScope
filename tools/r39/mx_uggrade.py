"""Only changed trajectories are replayed; no new independent samples."""
from mx_ugsolve import *
from dx_contactctl import joint_contact
from qx_stats import export
def sample(r,i,m,w):
    s=sw_sample(r,i);t=tag(r,i);j=NAMES.index("dual")
    with np.load(verify(DIR/"ueplan"/t)/"plan.npz")as f:p=dict(f)
    with np.load(verify(DIR/"ugsolve"/t)/"repair.npz")as f:x=dict(f)
    with np.load(verify(DIR/"ueexec"/t)/"real.npz")as f:y=f["y"][:,[0,ALL.index("dual")]].copy()
    old=p["moves"][:,j];new=x["new"];next_=y[:,1].copy()
    affected=(abs(old-new).max((1,2))>1.e-12)
    for k in np.flatnonzero(affected):
        z=np.vstack((p["prefix"][k],new[k]))
        q=real(s,m,w[k//4][0],r,i,k%4//2,(2,4)[k%2],z)
        assert abs(q["wire"][:38]-np.load(verify(DIR/"ueexec"/t)/"real.npz")["wire"][k,j,:38]).max()<1.e-8
        next_[k]=q["y"]
    a=p["role"][:,j];prev=((a==6)&(p["stats"][:,0]==0))|((a==7)&(p["stats"][:,1]==0))
    plant.robot.cache_clear()
    return np.concatenate((y,next_[:,None]),1),np.array([prev.sum(),affected.sum(),(p["stats"]==0).any(1).sum(),(x["stats"]==0).sum()])
def plan():
    f=F+("mx_uggrade.py",DIR/"ugsolve/summary/done.json",DIR/"ueexec/summary/done.json")
    q={"q"+str(j):Task("mx_uggrade.py",(j,),files=f+tuple(asset(g,r,i)for r,i in POP[j:j+4]for g in ("ueplan","ugsolve","ueexec")))for j in range(0,144,4)}
    q["summary"]=Task("mx_uggrade.py",("summary",),tuple(q));return q
def grade(out):
    d=[dict(np.load(dep("q"+str(j))/"cases.npz"))for j in range(0,144,4)]
    y=np.concatenate([a["y"]for a in d]);a=np.concatenate([b["stats"]for b in d])
    z=joint_contact(y,y[:,:,:1]);rows=[];idx=np.array(POP)[:,1]
    for g,I in (("all",idx>=0),("play",idx%4==2),("reversal",idx%4==3)):
        for j,k in ((1,"registered"),(2,"tight")):
            q=z["joint"][I,:,j].all(1);other=z["joint"][I,:,3-j].all(1)
            rows.append(dict(group=g,method=k,n=len(q),joint=int(q.sum()),only=int((q&~other).sum()),task=int(z["task"][I,:,j].all(1).sum()),
             high=int(z["over5"][I,:,j].any(1).sum()),cells=int(z["joint"][I,:,j].sum()),slide_mN=1000.*(y[I,:,0,1]-y[I,:,j,1]).mean()))
    export(out/"scores.csv",rows)
    result(dict(n=len(y),selected=int(a[:,0].sum()),replayed=int(a[:,1].sum()),affected=int(a[:,2].sum()),unresolved=int(a[:,3].sum())))
if __name__=="__main__":
    out=Path(os.environ["MX_OUT"])
    if sys.argv[1]=="summary":grade(out)
    else:
        j=int(sys.argv[1]);m=load_control(["fuse"]);w=weigh()
        z,a=zip(*(sample(r,i,m,w)for r,i in POP[j:j+4]))
        np.savez(out/"cases.npz",y=z,stats=a);result(dict(n=len(z)))
