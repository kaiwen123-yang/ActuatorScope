"""Evaluate all precomputed actions in two future continuations at both integration densities."""
from jx_project import LABELS,P_FILES,read_heads,HYPOTHESES,project,observe_cut
from jx_episode import init_law,init_world,load_control,sw_sample,run_stream,plant
from dx_duet import pack,save
from mx_flow import result,verify_graph,Task,dep
from dx_contactctl import joint_contact
from base39 import export
from scipy.stats import t as student
from pathlib import Path
import json,sys,os,numpy as np

ROOT=4020053
P_COUNT=72
CHUNK=2
METHODS=("stay",)+LABELS
def build(i,models,weights):
    sample=sw_sample(ROOT,i)
    ctl=init_law(sample,models[0],"fuse")
    world=init_world(sample,ROOT,i,2)
    past=[]
    try:
        for k in range(20):
            y=world.sensed(k)
            if k==0:ctl.start_step(y,sample[0]["d"]["m0"],sample[3])
            u=ctl.step(k,y)[0];past.append(u)
            if k<19:world.advance(k,u)
    finally:world.reset_parameters()
    origin=ctl.predict();ctx=observe_cut(ctl)
    v=[project(origin,ctx,models,weights,h,parity=True)for h in range(len(HYPOTHESES))]
    plant.robot.cache_clear()
    return dict(moves=np.stack([a[0]for a in v]),stats=np.stack([a[1]for a in v]),
                cost=np.array([a[2]for a in v]),prefix=np.stack(past))

def recheck(i,models,design):
    sample=sw_sample(ROOT,i)
    n=0;checks=0;trials=[]
    for repeat in (0,1):
        for sub in (2,4):
            def run(m):
                return run_stream(sample,models,"fuse","stay",ROOT,i,repeat,sub,(np.zeros(64,bool),True),fixed=m,keep=True)
            base=run(None);n+=1
            if sub==2:np.testing.assert_array_equal(design["prefix"],base["cmd"][:20])
            lab=int(base["decision"][6])
            answers=[base["y"]];used=[False];changes=[0.];cache={}
            for move in design["moves"][lab]:
                if abs(move).max()<=1.e-10:
                    answers.append(base["y"]);used.append(False);changes.append(0.);continue
                key=move.tobytes()
                if key not in cache:
                    q=run(move);n+=1
                    np.testing.assert_array_equal(q["cmd"][:25],base["cmd"][:25])
                    np.testing.assert_array_equal(q["evidence"],base["evidence"])
                    assert int(q["decision"][6])==lab
                    cache[key]=(q["y"],abs(q["cmd"]-base["cmd"]).max());checks+=1
                y,gap=cache[key];answers.append(y);used.append(gap>1.e-10);changes.append(gap)
            trials.append(dict(y=np.stack(answers),hyp=lab,used=np.array(used),gap=np.array(changes),stats=design["stats"][lab]))
    plant.robot.cache_clear()
    trial={k:v.reshape(2,2,*v.shape[1:])for k,v in pack(trials).items()}
    np.testing.assert_array_equal(trial["hyp"][0],trial["hyp"][1])
    return dict(trial,n=n,checks=checks)

def block(i,design,out):
    models=load_control(("fuse",))
    if design:weights=read_heads()
    else:buf=dict(np.load(dep("d"+str(i))/"bank.npz"))
    data=[]
    for m in range(CHUNK):
        q=build(i+m,models,weights)if design else recheck(i+m,models,{k:v[m]for k,v in buf.items()})
        data.append(q)
    values=pack(data)
    assert all(np.isfinite(v).all()for v in values.values())
    save(out/("bank.npz"if design else"test.npz"),**values)
    result(dict(first=i,size=CHUNK,design=design))

def score(out):
    buf=[dict(np.load(dep("t"+str(i))/"test.npz"))for i in range(0,P_COUNT,CHUNK)]
    f=lambda k:np.concatenate([q[k]for q in buf])
    y=f("y");used=f("used");s=f("stats");lab=f("hyp")
    assert y.shape==(P_COUNT,2,2,len(METHODS),41)
    rows=[];tests=[];pairs=[]
    for group,idx in (("all",np.arange(P_COUNT)),("new_family",np.flatnonzero(np.arange(P_COUNT)%4>=2))):
        v=y[idx];both={}
        for m,name in enumerate(METHODS):
            z=v[:,:,:,m,:40]
            st=s[idx,:,:,m-1]if m else np.zeros_like(s[idx,:,:,0])
            delta=z-v[:,:,:,0,:40]
            for b in (0,1):
                base=v[:,:,:,b,:40];marks=joint_contact(z,base)
                wins=marks["joint"].all(2)
                flags={k:int(a.any(2).sum())if k in ("burden","over5")else int(a.all(2).sum())for k,a in marks.items()}
                if b==0:
                    both[name]=np.column_stack((wins.mean(1),marks["task"].all(2).mean(1),marks["burden"].any(2).mean(1),
                          *[z[...,col].mean((1,2))for col in (0,1,3,4)]))
                rows.append(dict(group=group,method=name,reference=METHODS[b],n=len(idx),futures=wins.size,
                     direction=int((st[...,0]>1.e-10).all((1,2)).sum()),planned=int((st[...,2]>0.).all((1,2)).sum()),
                     issued=int(used[idx,:,:,m].all((1,2)).sum()),**flags,repeat=int(wins.all(1).sum()),
                     large=int((wins&((z-base)[...,1]<-.01).all(2)).sum()),full_N=z[...,0].mean(),slide_N=z[...,1].mean(),
                     xy_mm=z[...,3].mean(),peak_N=z[...,4].mean(),expected_drop_N=st[...,1].mean(),drop_N=-delta[...,1].mean()))
        for name in LABELS[1:]:
            for j,k in enumerate(("joint_vs_stay","task_vs_stay","burden_vs_stay","force_N","slide_N","xy_mm","peak_N")):
                tests.append((dict(group=group,method=name,reference="model",metric=k),(both[name]-both["model"])[:,j]))
    for row,q in tests:
        h=student.ppf(1.-.025/len(tests),len(q)-1)*q.std(ddof=1)/np.sqrt(len(q))
        pairs.append(dict(**row,n=len(q),delta=q.mean(),lo=q.mean()-h,hi=q.mean()+h,lower=int((q<0).sum())))
    export(out/"results.csv",rows);export(out/"pairs.csv",pairs)
    result(dict(seed=ROOT,n=P_COUNT,arms=METHODS,prefix_checks=int(f("checks").sum()),actual_runs=int(f("n").sum()),
       different_classes=int((lab[:,0,0]!=lab[:,0,1]).sum()),logical=int(np.prod(y.shape[:-1])),tests=len(tests),parity=P_COUNT*3))

def plan():
    verify_graph("jxlearn",True)
    jobs={f"d{i}":Task("mx_jxproject.py",("design",i),files=P_FILES)for i in range(0,P_COUNT,CHUNK)}
    for i in range(0,P_COUNT,CHUNK):jobs[f"t{i}"]=Task("mx_jxproject.py",("test",i),(f"d{i}",))
    jobs["summary"]=Task("mx_jxproject.py",("summary",),tuple(jobs))
    return jobs
if __name__=="__main__":
    key=sys.argv[1];out=Path(os.environ["MX_OUT"])
    if key=="summary":score(out)
    else:block(int(sys.argv[2]),key=="design",out)
