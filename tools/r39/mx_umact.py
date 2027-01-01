"""Independent scoring of the last re-fit on frozen 475. Keep previous policy choices for pairing."""
from mx_ueexec import *
from mx_umplan import FM
from dx_contactctl import joint_contact
from qx_stats import export
from scipy.stats import binomtest
def sample(r,i,m,w):
    t=tag(r,i)
    with np.load(verify(DIR/"umplan"/t)/"full.npz")as f:q=f["move"];role=f["role"]
    with np.load(verify(DIR/"ueplan"/t)/"plan.npz")as f:prefix=f["prefix"];moves=f["moves"]
    with np.load(verify(DIR/"ueexec"/t)/"real.npz")as f:y=f["y"];u=f["wire"]
    names=("hold","learned_selected","dual","expanded")
    R=y[:,[ALL.index(k)for k in names]]
    z=[];calls=0;changed=0;gap=0.
    s=sw_sample(r,i)
    for j,v in enumerate(q):
        changed+=int(not np.array_equal(v,moves[j,NAMES.index("dual")]))
        match=next((h for h,b in enumerate(moves[j])if np.array_equal(v,b)),None)
        if match is not None:score=y[j,len(REF)+match]
        else:
            rep=j%4//2;den=(2,4)[j%2]
            d=real(s,m,w[j//4][0],r,i,rep,den,np.vstack((prefix[j],v)))
            score=d["y"];calls+=1
            gap=max(gap,float(abs(u[j,0,:38]-d["wire"][:38]).max()))
        z.append(score)
    plant.robot.cache_clear()
    assert gap<1.e-9
    return np.concatenate((R,np.stack(z)[:,None]),1),dict(calls=calls,changed=changed,active=int((role>0).sum()),gap=gap)
def plan():
    f=FM+("mx_umact.py",DIR/"umplan/summary/done.json")
    q={"b"+str(j):Task("mx_umact.py",(j,),files=f+tuple(asset(g,r,i)for g in ("ueplan","ueexec","umplan")for r,i in POP[j:j+4]))for j in range(0,len(POP),4)}
    q["summary"]=Task("mx_umact.py",("summary",),tuple(q));return q
def grade(out):
    p=[dep("b"+str(j))for j in range(0,len(POP),4)]
    d=[json.loads((f/"result.json").read_text())for f in p]
    y=np.concatenate([np.load(f/"result.npz")["y"]for f in p]);s=joint_contact(y,y[:,:,:1]);g=1000.*(y[:,:,:1,1]-y[...,1]);rows=[]
    assert y.shape==(144,12,5,40)
    for group,mask in (("all",np.ones(144,bool)),("play",np.array(POP)[:,1]%4==2),("reversal",np.array(POP)[:,1]%4==3)):
        for j,k in enumerate(("hold","selected","mixed","extended","complete")):
            full=s["joint"][mask,:,j].all(1);old=s["joint"][mask,:,2].all(1)
            rows.append(dict(group=group,method=k,n=len(full),joint=int(full.sum()),regained=int((full&~old).sum()),lost=int((~full&old).sum()),
                task=int(s["task"][mask,:,j].all(1).sum()),high=int(s["over5"][mask,:,j].any(1).sum()),
                large=int((s["joint"][mask,:,j]&(g[mask,:,j]>10.)).all(1).sum()),cells=int(s["joint"][mask,:,j].sum()),slide_mN=g[mask,:,j].mean()))
    export(out/"scores.csv",rows)
    result(dict(n=len(y),gap=max(t["gap"]for t in d),**{k:sum(t[k]for t in d)for k in ("calls","changed","active")}))
if __name__=="__main__":
    out=Path(os.environ["MX_OUT"])
    if sys.argv[1]=="summary":grade(out)
    else:
        j=int(sys.argv[1]);m=load_control(["fuse"]);w=weigh()
        a,b=zip(*(sample(r,i,m,w)for r,i in POP[j:j+4]))
        np.savez(out/"result.npz",y=a);result(dict(gap=max(t["gap"]for t in b),**{k:sum(t[k]for t in b)for k in ("calls","changed","active")}))
