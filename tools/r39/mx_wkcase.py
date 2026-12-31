"""Retest the single observed large response in an untrained drive family. Do not promote a selected example."""
from mx_wkcontrol import LABELS,SOURCES,tag,sw_sample,DIR,Task,dep,verify,np,Path,os,sys,json,export,result,joint_contact
from mx_wdtrial import load_control,weigh,episode,wrap
R=4370031
I=3
PROGRAMS=("hold","short","previous","common","joint_mix","joint_opt","individual_end","individual_opt")
INDEX=[LABELS.index(k)for k in PROGRAMS]
F=SOURCES+("mx_wkcontrol.py","mx_wkcase.py",DIR/"wkcontrol"/tag(R,I)/"done.json",
     DIR/"wkcontrol"/("x"+tag(R,I))/"done.json",DIR/"wkcontrol/summary/done.json",
     DIR.parents[1]/"work/experiments/r39/wk_boundary.md")
def settings():
    q=[("observed",0,(2,4),2)]
    q+=[("noise",j,(2,4),4)for j in range(2,66,4)]
    q+=[("refine",j,(8,16),1)for j in range(4)]
    return q
def run(label,j,out):
    f=next(v for v in settings()if v[0]==label and v[1]==j)
    z=np.load(verify(DIR/"wkcontrol"/tag(R,I))/"locked.npz")
    assert not z["tap"][:,INDEX].any()
    u=z["actions"][:,INDEX]
    s=sw_sample(R,I);m=load_control(["fuse"]);ws=weigh()
    count=0;values=[]
    for r in range(j,j+f[3]):
        cells=[]
        for i,w in enumerate(ws):
            for sub in f[2]:
                memo={};ys=[]
                for a in u[i]:
                    k=a.tobytes()
                    if k not in memo:
                        v=episode(s,m,w[0],R,I,0,wrap(a),sub=sub,rep=r)
                        if memo:np.testing.assert_array_equal(v["cmd"][:30],start)
                        else:start=v["cmd"][:30]
                        memo[k]=v["y"];count+=1
                    ys.append(memo[k])
                cells.append(ys)
        values.append(cells)
    g=0.;y=np.array(values)
    if label=="observed":
        previous=np.load(verify(DIR/"wkcontrol"/("x"+tag(R,I)))/"scored.npz")["y"]
        old=previous[:,:,INDEX].reshape(3,2,2,len(INDEX),40).transpose(1,0,2,3,4)
        g=float(abs(old.reshape(y.shape)-y).max());assert g<1.e-8
    assert y.shape==(f[3],6,len(INDEX),40)
    np.savez(out/"values.npz",y=y)
    result(dict(start=j,count=f[3],calls=count,gap=g))
def close(out):
    logs=[];rows=[];details=[]
    for name in ("observed","noise","refine"):
        vals=[]
        for t,j,subs,n in settings():
            if t!=name:continue
            p=dep(t+str(j));vals.append(np.load(p/"values.npz")["y"]);logs.append(json.loads((p/"result.json").read_text()))
        y=np.concatenate(vals);b=y[:,:,:1]
        v=joint_contact(y,b);F=b[...,1]-y[...,1]
        for h,k in enumerate(PROGRAMS):
            joint=v["joint"][:,:,h].all(1)
            high=v["over5"][:,:,h].any(1)
            large=F[:,:,h].min(1)>.01
            rows.append(dict(group=name,method=k,n=len(y),task=v["task"][:,:,h].all(1).sum(),complete=joint.sum(),
               gain=large.sum(),large=(large&joint).sum(),high=high.sum(),min_mN=1000.*F[:,:,h].min(),mean_mN=1000.*F[:,:,h].mean()))
            for r in range(len(y)):
                d=y[r,:,h,16:]-b[r,:,0,16:]
                details.append(dict(group=name,method=k,draw=r+(2 if name=="noise"else 0),
                       task=int(v["task"][r,:,h].all()),complete=int(joint[r]),large=int(joint[r]and large[r]),
                       min_mN=F[r,:,h].min()*1000.,fine_mN=F[r,1::2,h].min()*1000.,coarse_mN=F[r,::2,h].min()*1000.,
                       I_mA=d[:,np.r_[0:6,12:18]].max()*1000.,T_mNm=d[:,np.r_[6:12,18:24]].max()*1000.))
    export(out/"summary.csv",rows);export(out/"details.csv",details)
    result(dict(root=R,parent=I,calls=sum(v["calls"]for v in logs),gap=max(v["gap"]for v in logs)))
def plan():
    q={t+str(i):Task("mx_wkcase.py",(t,i),files=F)for t,i,_,_ in settings()}
    q["summary"]=Task("mx_wkcase.py",("summary",),tuple(q));return q
if __name__=="__main__":
    out=Path(os.environ["MX_OUT"])
    if sys.argv[1]=="summary":close(out)
    else:run(sys.argv[1],int(sys.argv[2]),out)
