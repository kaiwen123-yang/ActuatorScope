"""Separate planned and unintended command deviations. Counterfactual hybrids are evaluation only."""
from mx_tcexec import (DEV,DIR,tag,Task,old,plans,read,control,asset,verify,result,dep,KIND,EFILES,T,np,
                        os,sys,json,Path,export,weigh,load_control)
from mx_ylbank import sw_sample,plant,packseq
from yc_feedback import evaluate,privileged
from tc_score import evaluate as compare,save
from zk_io import init_world,report,controller
from vb_signal import sense
F=EFILES+("mx_tcexec.py","mx_tcfactor.py","tc_score.py",
          "vb_signal.py","zk_io.py","jx_episode.py",DIR/"tcgrade/summary/done.json")
KEY=("coarse","tiny","cut","scale15")
MIX=("live","ideal","freeze1","exact1","restore","only1")
NAMES=("hold",)+tuple(k+"_"+m for k in KEY for m in MIX)
def history(s,m,w,r,i):
    a=controller(s,m,w,geometry=False)
    env=init_world(s,r,i,2,0)
    x=[];sign=[]
    try:
        for k in range(25):
            y=env.sensed(k)
            if not k:a.start_step(y,s[0]["d"]["m0"],s[3])
            u=a.step(k,y)[0];x.append(sense(a,k,y,u));sign.append(u)
            if k<24:env.advance(k,u)
        return np.stack(x),np.stack(sign)
    finally:env.reset_parameters()
def run(r,i):
    s=sw_sample(r,i);m=load_control(["fuse"]);ws=weigh()
    ref=old(r,i);data=read(r,i,("cmd","raw","joint_M"))
    alpha=plans(r,i)["alpha"]
    rows=[];replay=[];features=[];gap=0.;checks=0
    with np.load(verify(DIR/"tcexec"/tag(r,i))/"path.npz")as f:Y=f["y"]
    for h,w in enumerate(ws):
        w=w[0];x,first=history(s,m,w,r,i)
        np.testing.assert_array_equal(first,data["cmd"][h])
        features.append(x)
        for c in range(4):
            den=(2,4)[c%2];rep=c//2
            held=ref["wire"][h,c];b=ref["y"][h,c,0]
            y=[b];meter=[]
            for kind in KEY:
                j=KIND.index(kind)
                plan,H,_=control({"joint_M":data["joint_M"][h]},alpha[h,j])
                q=evaluate(s,m,w,r,i,0,den,rep,plan,H,data["raw"][h].astype(float),"full")
                gap=max(gap,float(abs(q["y"]-Y[h,c,j]).max()))
                observed=q["cmd"][25:]-held[25:];delta=observed-plan
                # Ideal copies all 6 from plan; exact1 repairs first axis only; restore uses
                # the baseline planner's first-axis signed increment with the selected rest.
                own=(T@alpha[h,0]).reshape(39,6)
                a=observed.copy();a[:,0]=0.
                d=observed.copy();d[:,0]=plan[:,0]
                e=observed.copy();e[:,0]=own[:,0]
                f=observed.copy();f[:,1:]=0.
                y.append(q["y"])
                memo={}
                for z in (plan,a,d,e,f):
                    key=z.tobytes()
                    if key not in memo:
                        v,u=privileged(s,m,w,r,i,den,rep,held,z)
                        memo[key]=v
                        # Projection may clip a hybrid; record the discrepancy.
                        gap0=float(abs((u[25:]-held[25:])-z).max())
                        checks+=int(gap0>1.e-9)
                    y.append(memo[key])
                meter.append(np.array([abs(plan[:,0]).max(),abs(observed[:,0]).max(),abs(delta[:,0]).max(),
                            abs(delta).max(),np.sqrt((delta[:,0]**2).mean()),q["defect"]]))
            rows.append(y);replay.append(meter)
    plant.robot.cache_clear()
    assert gap<1.e-8
    return dict(y=np.asarray(rows),features=np.stack(features),deviation=np.asarray(replay)),dict(r=r,i=i,clipped=checks,gap=gap)
def plan():
    p={tag(r,i):Task("mx_tcfactor.py",(r,i),files=F+(asset(r,i),
            *(DIR/g/tag(r,i)/"done.json"for g in ("tbref","tcplan","tcexec")))) for r,i in DEV}
    p["summary"]=Task("mx_tcfactor.py",("summary",),tuple(p));return p
def grade(out):
    z=[];checks=[]
    for r,i in DEV:
        p=dep(tag(r,i));checks.append(json.loads((p/"result.json").read_text()))
        with np.load(p/"factor.npz")as f:z.append(dict(f))
    a=np.stack([v["y"]for v in z])
    tests=tuple((k+"_"+m,k+"_live")for k in KEY for m in MIX[1:])
    scored=compare(a,NAMES,DEV,tests,0)
    dev=np.stack([x["deviation"]for x in z])
    keys=("plan1","actual1","drift1","drift_all","rms1","clip")
    scored["drift"]=[dict(method=k,feature=name,median_urad=np.median(dev[:,:,j,h])*1.e6,
                    mean_urad=dev[:,:,j,h].mean()*1.e6,p95_urad=np.quantile(dev[:,:,j,h],.95)*1.e6)
                    for j,k in enumerate(KEY)for h,name in enumerate(keys)]
    save(out,scored)
    result(dict(n=len(a),logical=int(np.prod(a.shape[:-1])),changed_by_clip=sum(q["clipped"]for q in checks),
                  gap=max(q["gap"]for q in checks)))
if __name__=="__main__":
    out=Path(os.environ["MX_OUT"])
    if sys.argv[1]=="summary":grade(out)
    else:
        v,meta=run(*map(int,sys.argv[1:]))
        np.savez(out/"factor.npz",**v);result(meta)
