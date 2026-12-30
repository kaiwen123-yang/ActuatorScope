"""Frozen direction models before future branches. Recompute both densities, no label from true dynamics."""
import os,sys
from pathlib import Path
from jx_tangent import *
from jx_episode import init_law,init_world,run_stream,load_control,plant,sw_sample,compute_bank
from mx_jxlimits import summarize
from mx_flow import Task,dep,result,verify_graph
from dx_duet import pack,save
from base39 import export
from dx_contactctl import joint_contact
from scipy.stats import t as student

FILES=Z_FILES+("mx_jxlimits.py","mx_jxproject.py","mx_jxpace.py",DIR/"jxlimits/summary/done.json")
STEP=3
NAMES=("stay",*Z_EDITS)
def designs(i,models,weights):
    sample=sw_sample(Z_ROOT,i)
    env=init_world(sample,Z_ROOT,i,2)
    agent=init_law(sample,models[0],"fuse")
    commands=[]
    try:
        for k in range(20):
            y=env.sensed(k)
            if not k:agent.start_step(y,sample[0]["d"]["m0"],sample[3])
            u=agent.step(k,y)[0];commands.append(u)
            if k<19:env.advance(k,u)
    finally:env.reset_parameters()
    origin=agent.predict()
    table,stats,_,_=make_bank(origin,observe_cut(agent),models[1]["fuse"],models[3],weights,tuple(Z_EDITS))
    base=compute_bank(origin,models[1]["fuse"],models[3],("stack",))[0]
    np.testing.assert_array_equal(table[:,0],base[:,0])
    plant.robot.cache_clear()
    return dict(table=table,stats=stats,commands=np.stack(commands))

def replay(i,m,d):
    sample=sw_sample(Z_ROOT,i)
    runs=0;rows=[]
    for j in (0,1):
        for sub in (2,4):
            def execute(move):
                return run_stream(sample,m,"fuse","stay",Z_ROOT,i,j,sub,(np.zeros(64,bool),True),fixed=move,keep=True)
            ref=execute(None);runs+=1
            if sub==2:np.testing.assert_array_equal(ref["cmd"][:20],d["commands"])
            h=int(ref["decision"][6])
            ys=[ref["y"]];used=[False]
            for move in d["table"][h]:
                if abs(move).max()<=1.e-10:ys.append(ref["y"]);used.append(False);continue
                z=execute(move);runs+=1
                np.testing.assert_array_equal(ref["cmd"][:25],z["cmd"][:25])
                np.testing.assert_array_equal(ref["evidence"],z["evidence"])
                ys.append(z["y"]);used.append(abs(z["cmd"]-ref["cmd"]).max()>1.e-10)
            rows.append(dict(y=np.stack(ys),used=np.array(used),label=h))
    plant.robot.cache_clear()
    a={k:v.reshape(2,2,*v.shape[1:])for k,v in pack(rows).items()}
    np.testing.assert_array_equal(a["label"][0],a["label"][1])
    return dict(a,runs=runs)
def block(first,key,out):
    m=load_control(("fuse",))
    if key=="d":weights={k:read_angle(k)for k in ("direct","shared","memory")}
    else:data=dict(np.load(dep("d"+str(first))/"bank.npz"))
    v=[]
    for j in range(STEP):
        i=first+j
        v.append(designs(i,m,weights)if key=="d"else replay(i,m,{k:a[j]for k,a in data.items()}))
    values=pack(v);assert all(np.isfinite(z).all()for z in values.values())
    save(out/("bank.npz"if key=="d"else"feedback.npz"),**values)
    result(dict(first=first,n=STEP))

def finish(out):
    data=[dict(np.load(dep("t"+str(i))/"feedback.npz"))for i in range(0,Z_SIZE,STEP)]
    cat=lambda k:np.concatenate([q[k]for q in data])
    y=cat("y");used=cat("used");runs=int(cat("runs").sum())
    assert y.shape==(Z_SIZE,2,2,len(NAMES),41)
    rows=[];measures={};tests=[];pairs=[]
    for j,name in enumerate(NAMES):
        z=y[:,:,:,j,:40]
        a=joint_contact(z,y[:,:,:,0,:40])
        flags={k:int(x.any(2).sum())if k in ("over5","burden")else int(x.all(2).sum())for k,x in a.items()}
        rows.append(dict(method=name,seed=Z_ROOT,parents=len(y),futures=2*len(y),issued=int(used[:,:,:,j].all((1,2)).sum()),
              **flags,full_N=z[...,0].mean(),slide_N=z[...,1].mean(),peak_N=z[...,4].mean(),xy_mm=z[...,3].mean(),
              calls=runs,prefix_checks=runs-4*len(y)))
        measures[name]=np.column_stack([a["task"].all(2).mean(1),a["joint"].all(2).mean(1),a["burden"].any(2).mean(1),
            *[z[...,k].mean((1,2))for k in (0,1,4,3)]])
    for k in NAMES:
        if k==Z_MAIN:continue
        for j,metric in enumerate(("task","joint","burden","full_N","slide_N","peak_N","xy_mm")):
            tests.append((dict(method=Z_MAIN,reference=k,metric=metric),(measures[Z_MAIN]-measures[k])[:,j]))
    for meta,d in tests:
        h=student.ppf(1.-.025/len(tests),len(d)-1)*d.std(ddof=1)/np.sqrt(len(d))
        pairs.append(dict(**meta,n=len(d),delta=d.mean(),lo=d.mean()-h,hi=d.mean()+h,lower=int((d<0).sum())))
    export(out/"results.csv",rows);export(out/"pairs.csv",pairs)
    summarize(y,NAMES,Z_ROOT,out)
def plan():
    for g in ("jxangles","jxlimits"):verify_graph(g,True)
    tasks={f"d{i}":Task("mx_jxorient.py",("d",i),files=FILES)for i in range(0,Z_SIZE,STEP)}
    for i in range(0,Z_SIZE,STEP):tasks[f"t{i}"]=Task("mx_jxorient.py",("t",i),(f"d{i}",))
    tasks["summary"]=Task("mx_jxorient.py",("summary",),tuple(tasks))
    return tasks
if __name__=="__main__":
    key=sys.argv[1];out=Path(os.environ["MX_OUT"])
    if key=="summary":finish(out)
    else:block(int(sys.argv[2]),key,out)
