"""Does a privileged two-draw direction survive different feedback noise?
Reconstruct it without ever using the extra futures, then recheck all original outcomes."""
from mx_zupilot import (UF,JOBS,NAMES,case,settings,keys,program,verify,DIR,np,json,export,joint_contact,
                    os,sys,Path,Task,result,dep,episode,wrap,IDX)
from mx_core import Geometry
from zs_basis import EPS
METHODS=("wide","pair","early")
SUFFIX=(1.,.36,.10)
VIEWS=("wide","pair","early","privileged_1","privileged_36","privileged_10")
def lock(j,out):
    d=np.load(verify(DIR/"zupilot"/case(j))/"lock.npz")
    q=verify(DIR/"zsdata"/("pfit"+str(j//2*2)))
    x=np.load(q/"legal.npz")
    y=np.load(verify(DIR/"zsdata"/("fit"+str(j//2*2)))/"teacher.npz")["y"][j%2]
    v=y[...,IDX];G=(v[...,1:61,:]-v[...,61:,:]).swapaxes(-1,-2)/(2.*EPS)
    plans=[]
    for i in (0,1):
        h=dict(q=x["q"][j%2,i],scale=x["scale"][j%2,i],response=G[i])
        u,*_=program(h,Geometry(h["q"][0]),G[i].mean(0),kind="equal",mode="physical")
        plans.append([d["z"][i,NAMES.index(t)]for t in METHODS]+[u*factor for factor in SUFFIX])
    np.savez(out/"lock.npz",z=plans)
    result(dict(j=j,conditions=2))
def play(j,out):
    r,i,tap,s,m,w=settings(j)
    d=np.load(dep(case(j))/"lock.npz")["z"]
    t=np.load(verify(DIR/"zupilot"/("test"+str(j)))/"evaluation.npz")["y"]
    prev=t[:,:,[0,*[1+NAMES.index(a)for a in METHODS],-5,-4,-3]]
    y=[];calls=0
    for a,g in enumerate(keys(i)):
        rows=[]
        for k in range(10):
            buf={};row=[]
            for u in [np.zeros((39,6)),*d[a]]:
                key=u.tobytes()
                if key not in buf:
                    buf[key]=episode(s,m,w,r,g,tap,wrap(u),rep=k)["y"];calls+=1
                row.append(buf[key])
            rows.append(row)
        y.append(rows)
    y=np.array(y);gap=float(abs(y[:,:2]-prev).max())
    assert gap<1.e-7
    unchanged=np.all(t[:,:,-6,:]==t[:,:,0,:],axis=(1,2))
    np.savez(out/"effects.npz",y=y,unchanged=unchanged)
    result(dict(calls=calls,max_gap=gap))
def close(out):
    fs=[dep("eval"+str(j))for j in JOBS];meta=[json.loads((p/"result.json").read_text())for p in fs]
    tab=[np.load(p/"effects.npz")for p in fs]
    y=np.stack([a["y"]for a in tab]);unchanged=np.stack([a["unchanged"]for a in tab])
    b=y[:,:,:,:1];v=y[:,:,:,1:];s=joint_contact(v,b);gain=b[...,1]-v[...,1]
    rows=[]
    for j,t in enumerate(VIEWS):
        a=s["joint"][:,:,:,j];original=a[:,:,:2].all(2);new=a[:,:,2:]
        useful=new&(gain[:,:,2:,j]>.01)
        rows.append(dict(method=t,parents=24,cases=48,paired=int(original.sum()),
              lost_by_preview=int((original&unchanged).sum())if j>=3 else "",
              initial_medium_N=float(np.median(gain[:,:,:2,j].min(2)[original])),
              future_draws=8,pass_draws=int(new.sum()),large_draws=int(useful.sum()),
              pass8=int(new.all(2).sum()),all10=int(a.all(2).sum()),large8=int(useful.all(2).sum()),
              high8=int(s["over5"][:,:,2:,j].any(2).sum()),mean_N=float(gain[:,:,2:,j].mean())))
    export(out/"stability.csv",rows)
    result(dict(n=24,calls=sum(z["calls"]for z in meta),gap=max(z["max_gap"]for z in meta),
       unchanged=int(unchanged.sum()),cases=48))
def plan():
    jobs={};src=UF+("mx_zupilot.py",)
    for j in JOBS:
        f=src+(DIR/"zupilot"/case(j)/"done.json",DIR/"zupilot"/("test"+str(j))/"done.json",
               *tuple(DIR/"zsdata"/(p+str(j//2*2))/"done.json"for p in ("fit","pfit")))
        jobs[case(j)]=Task("mx_zufuture.py",("lock",j),files=f)
        jobs["eval"+str(j)]=Task("mx_zufuture.py",("play",j),(case(j),))
    jobs["summary"]=Task("mx_zufuture.py",("report",),tuple(jobs))
    return jobs
if __name__=="__main__":
    cmd=sys.argv[1];out=Path(os.environ["MX_OUT"])
    if cmd=="report":close(out)
    else:dict(lock=lock,play=play)[cmd](int(sys.argv[2]),out)
