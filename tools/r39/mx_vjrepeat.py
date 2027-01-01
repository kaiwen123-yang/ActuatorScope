"""Does the single selected rolling success remain under new noise? Separate from 461 statistics."""
from vd_run import *
from mx_vcbase import read,group
from yc_feedback import evaluate
from zs_basis import matrix
from dx_contactctl import joint_contact
from mx_flow import TOP
R=4610031
I=2
LABEL=("hold","coarse","late","rolling","combined")
FILES2=FILES+("mx_vjrepeat.py","mx_vcref.py","mx_vdmain.py","yc_feedback.py","zs_basis.py",TOP/"experiments/r39/vj_protocol.md",
   DIR/"vcbase"/group(R,I)/"done.json",DIR/"vcref"/tag(R,I)/"done.json",DIR/"vdmain"/tag(R,I)/"done.json",DIR/"vegrade/summary/done.json")
def check(t):
    a=read(R,I);b=bank();m,w,n=b;s=sw_sample(R,I);T=matrix()[:,12:]
    rows=[];gap=0.;cmd=0.
    for h in range(3):
        z=a["alpha"][h,0];v=(T@z).reshape(39,6);H=a["joint_M"][h].astype(float)@z;M=a["raw"][h].astype(float)
        for den in (2,4):
            b0=episode(s,m,w[h][0],R,I,0,wrap(a["references"][h,0]),sub=den,rep=t)
            c=evaluate(s,m,w[h][0],R,I,0,den,t,v,H,M)
            roll=execute(s,R,I,b,h,t,den,return_cache=True,**config("rolling"))
            orig=execute(s,R,I,b,h,t,den,reuse=roll["cache"],**config("late"))
            plus=execute(s,R,I,b,h,t,den,**config("combined"))
            cmd=max(cmd,float(abs(roll["u"][:38]-orig["u"][:38]).max()))
            obs=np.stack([q["y"]for q in (b0,c,orig,roll,plus)]);rows.append(obs)
            if t<2:
                idx=2*t+den//2-1
                with np.load(verify(DIR/"vcref"/tag(R,I))/"scores.npz")as p,np.load(verify(DIR/"vdmain"/tag(R,I))/"live.npz")as q:
                    old=np.concatenate((p["y"][h,idx,[0,5]],q["y"][h,idx,[3,2,0]]))
                    gap=max(gap,float(abs(obs-old).max()))
    plant.robot.cache_clear()
    assert max(gap,cmd)<1.e-8 and np.isfinite(rows).all()
    return np.array(rows),dict(draw=t,gap=gap,cmd=cmd)
def trial(t):return "n"+str(t)
def plan():
    q={trial(t):Task("mx_vjrepeat.py",(t,),files=FILES2)for t in range(34)}
    q["summary"]=Task("mx_vjrepeat.py",("summary",),tuple(q));return q
def grade(out):
    a=[dep(trial(t))for t in range(34)]
    meta=[json.loads((p/"result.json").read_text())for p in a]
    y=np.stack([np.load(p/"repeat.npz")["y"]for p in a])
    assert y.shape==(34,6,len(LABEL),40)
    p=joint_contact(y,y[:,:,:1]);g=(y[:,:,:1,1]-y[...,1])*1000.
    d=[];scores=[]
    for j,k in enumerate(LABEL):
        for t in range(34):
            d.append(dict(draw=t,method=k,task=int(p["task"][t,:,j].all()),joint=int(p["joint"][t,:,j].all()),
                large=int((p["joint"][t,:,j]&(g[t,:,j]>10.)).all()),high=int(p["over5"][t,:,j].any()),cells=int(p["joint"][t,:,j].sum()),
                gain_mN=g[t,:,j].mean(),min_mN=g[t,:,j].min()))
        for label,I0 in (("original",range(2)),("extra",range(2,34))):
            q=[v for v in d if v["method"]==k and v["draw"]in I0]
            scores.append(dict(method=k,group=label,n=len(q),**{f:sum(x[f]for x in q)for f in ("task","joint","large","high","cells")},
               average_mN=np.mean([x["gain_mN"]for x in q]),minimum_mN=min(x["min_mN"]for x in q)))
    export(out/"draws.csv",d);export(out/"scores.csv",scores)
    result(dict(root=R,parent=I,systems=1,calls=int(np.prod(y.shape[:-1])),gap=max(x["gap"]for x in meta),wire=max(x["cmd"]for x in meta)))
if __name__=="__main__":
    out=Path(os.environ["MX_OUT"])
    if sys.argv[1]=="summary":grade(out)
    else:
        z,s=check(int(sys.argv[1]));np.savez(out/"repeat.npz",y=z);result(s)
