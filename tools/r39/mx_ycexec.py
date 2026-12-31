"""Unseal scores separately after all policies have been signed. Actor has no access to any other rollout."""
from mx_yccheck import SOURCE,ARMS,POP,T,task,tag,reader,read,DIR,verify,dep,Task,Path,result,os,np,json,sys,export,evaluate,sw_sample,load_control,weigh
from mx_ycplan import methods,acts
from mx_ycbench import LABELS,REFS
from yc_feedback import privileged
from zk_io import episode
from zk_solve import wrap
F=tuple(dict.fromkeys(SOURCE+("mx_ycexec.py","mx_ycbench.py",DIR/"ycbench/summary/done.json",DIR/"ycplan/summary/done.json",
                         DIR/"yccheck/summary/done.json",DIR.parents[1]/"work/experiments/r39/yc_authority.md")))
EXTRA=("blind","half","static_update","same_m_physics","same_m_direct","same_m_gru","physical_learned","reference","zero","oracle","oracle_physics")
def policies(t):
    if t:return (*acts(t),"frozen")
    return (*acts(0),*EXTRA)
def loadplan(r,i,t):
    with np.load(verify(DIR/"ycplan"/task(r,i,t))/"choice.npz")as d:return d["alpha"]
def compiled(r,i,t):
    a=loadplan(r,i,t)
    maps={k:read(k,t,r,i,("M",))["M"].astype(float) for k in (("joint","direct")if t else ("joint","direct","recurrent"))}
    d=reader(r,i,t,("K","raw","cmd"))
    maps["physics"]=d["K"][:,: ,49:].astype(float)
    if t:q0=loadplan(r,i,0)[:,1]
    records=[]
    for h in range(3):
        z=[]
        for name in policies(t):
            source={"physical_learned":"physics","oracle_physics":"physics"}.get(name,name)
            u=a[h,acts(t).index(source)]if source in acts(t)else a[h,1]
            mk="joint";mode="full"
            if name=="zero":u=u*0.
            if name=="frozen":u=q0[h]
            if name in ("physics","aligned_physics","same_m_physics"):mk="physics"
            if name in ("direct","same_m_direct"):mk="direct"
            if name in ("recurrent","same_m_gru"):mk="recurrent"
            if name in ("blind","half"):mode=name
            if name=="static_update":mode="static"
            stream=(T@u).reshape(39,6);y=maps[mk][h]@u
            z.append((stream,y,mode))
        records.append(z)
    return records,d["raw"].astype(float),d["cmd"]
def teacher(r,i):
    with np.load(verify(DIR/"ycbench"/tag(r,i))/"responses.npz")as f:return f["y"],f["wire"]
def run(r,i,t,out):
    data,sensors,cmd=compiled(r,i,t)
    s=sw_sample(r,i);m=load_control(["fuse"]);weights=weigh()
    y0,commands=teacher(r,i)
    labels=policies(t);v=ARMS.index(t);hold=LABELS.index(f"a{t}_hold")
    y=np.zeros((3,4,len(labels),40))
    error=np.zeros((3,4,len(labels),5))
    cmdgap=np.zeros((3,4,len(labels),39,6),dtype="f")
    calls=0;diff=0.;gap=0.;missing=0
    for h,w in enumerate(weights):
        w=w[0]
        for block,(rep,den) in enumerate(((0,2),(0,4),(1,2),(1,4))):
            memo={};baseline=commands[h,block,v]
            for j,(label,(z,H,mode))in enumerate(zip(labels,data[h])):
                if label.startswith("oracle"):
                    score,u=privileged(s,m,w,r,i,den,rep,baseline,z)
                    calls+=1;b=baseline;err=0.
                elif label=="reference":
                    q=episode(s,m,w,r,i,t,wrap(z),sub=den,rep=rep)
                    calls+=1;score=q["y"];u=q["cmd"];b=baseline;err=0.
                else:
                    key=z.tobytes(),H.tobytes(),mode
                    if key not in memo:
                        memo[key]=evaluate(s,m,w,r,i,t,den,rep,z,H,sensors[h],mode)
                        calls+=1
                    q=memo[key];score=q["y"];u=q["cmd"];b=q["base"];err=q["defect"]
                    if not z.any():diff=max(diff,float(abs(score-y0[h,block,hold]).max()),float(abs(u-baseline).max()))
                if den==2:np.testing.assert_array_equal(u[:25],cmd[h])
                gap=max(gap,float(abs(u[:30]-baseline[:30]).max()))
                d=u[25:]-baseline[25:]
                y[h,block,j]=score;cmdgap[h,block,j]=d
                error[h,block,j]=[abs(z).max(),abs(d).max(),np.sqrt(np.mean((d-z)**2)),
                                   np.sqrt(np.mean((b[25:]-baseline[25:])**2)),err]
    assert diff<1.e-10 and gap<1.e-10 and np.isfinite(y).all()and np.isfinite(error).all()
    np.savez(out/"closed.npz",y=y,errors=error,changed=cmdgap)
    result(dict(r=r,i=i,t=t,calls=calls,logical=12*len(labels),identity=diff,lead=gap))
def plan():
    jobs={}
    for t in ARMS:
        for r,i in POP:
            x=task(r,i,t)
            f=F+(DIR/"ycplan"/x/"done.json",DIR/"ycplan"/task(r,i,0)/"done.json",
                  DIR/"ycbench"/tag(r,i)/"done.json",DIR/"ycscene"/x/"done.json")
            jobs[x]=Task("mx_ycexec.py",(r,i,t),files=f)
    jobs["summary"]=Task("mx_ycexec.py",("summary",),tuple(jobs));return jobs
if __name__=="__main__":
    out=Path(os.environ["MX_OUT"])
    if sys.argv[1]=="summary":
        info=[json.loads((dep(task(r,i,t))/"result.json").read_text())for t in ARMS for r,i in POP]
        result(dict(n=len(POP),histories=9*len(POP),logical=sum(a["logical"]for a in info),calls=sum(a["calls"]for a in info),
           identity=max(a["identity"]for a in info),lead=max(a["lead"]for a in info)))
    else:run(*map(int,sys.argv[1:]),out)
