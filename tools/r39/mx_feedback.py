"""Transfer check under a changed feedback gain. No lookup of any study future before prediction."""
from mx_finetune import *
from mx_forkscore import score,read_runs
from collections import defaultdict
from scipy.stats import t as student
import csv

# Fixed trained-law reference and one new feedback gain on exactly the same starting states.
GAINS=(.18,.32)
ROOT=3992202
N=128
STEP=8
ALTS=("original","trace","pair")
SCRIPTS=tuple(f"mx_{x}.py"for x in ("core","tasks","policy","roll","linear","pack","learn",
 "belief","train","test","fork","forkscore","choice","finetune","branches"))

def fitted(kind,version,seed,device="cuda"):
    if version=="original":return model(kind,seed,device)
    p=verify(DIR/"finetune"/f"{kind}_{version}_{seed}")/"trained.pt"
    o=torch.load(p,weights_only=True,map_location="cpu")
    assert o["kind"]==kind and o["mode"]==version and o["seed"]==seed and o["steps"]==NITER
    m=Model(kind);m.load_state_dict(o["state"]);m.to(device).eval()
    return m

@torch.no_grad()
def forecast(inputs,kind,version,seed):
    m=fitted(kind,version,seed)
    n=len(inputs["task"]);shape=(n,len(ALL),2,5)
    pack={k:torch.tensor(v.reshape(n*16,*v.shape[2:]),device="cuda")for k,v in inputs.items()}
    blocks=[]
    for start in range(0,n,16):
        rows=torch.arange(start*16,min(start+16,n)*16,device="cuda")
        x={k:v[rows].repeat_interleave(10,0)for k,v in pack.items()}
        law=torch.tensor(GAINS,device="cuda",dtype=torch.float32).repeat_interleave(5).repeat(len(rows))
        c=torch.tensor(OPTIONS,device="cuda",dtype=torch.float32).repeat(len(rows)*2)
        y,cmd,err=calc(x,law,c,m)
        blocks.append([v.cpu().numpy() for v in (y,cmd,err)])
    y,cmd,err=[np.concatenate(v).reshape(*shape,4,-1) for v in zip(*blocks)]
    metric,ok,w=reduce_score(y,err,inputs)
    choices=choose(metric,ok,w)
    for j in (0,12):
        np.testing.assert_array_equal(choices[:,j],choices[:,j+1])
        np.testing.assert_allclose(y[:,j],y[:,j+1],rtol=1.e-5,atol=1.e-5)
    return dict(y=y,cmd=cmd,error=err,score=metric,ok=ok,choice=choices,worst=w)

def action_roll(tr,arm,cut,state,x,ix,gain,option,perturb=None):
    arm.restore(state)
    q=tr.q0
    prev=x["bias"][ix].astype(float)
    segments=[];us=[]
    for j in range(4):
        v=arm.x[12:18]-q
        u=x["base"][ix,j]+float(PROFILE[j])*float(option)*x["direction"][ix].astype(float)
        u+=gain*(x["ref"][ix,j]-v)
        if perturb is not None:u+=perturb[j]
        d=float(x["slew"][ix])
        prev=np.clip(u,np.maximum(x["lower"][ix],prev-d),np.minimum(x["upper"][ix],prev+d))
        t=cut+j*50
        segments.append(arm.step(q+prev,tr.e[t:t+50]))
        us.append(prev)
    h=np.concatenate(segments);p=h.reshape(4,50,-1)
    b=np.vstack([h[50::50],arm.step(q+prev,tr.e[cut+200:cut+201])])
    g=arm.geo
    net=b[:,54:57]@tr.axis
    if tr.task=="brake":net,_=axial_weight(b[:,12:18],b[:,18:24],b[:,32:38],tr.mass)
    label=np.c_[b[:,12:18]-q,b[:,24:30]-g.g0/plant.KT,b[:,32:38]-g.g0,b[:,18:24],
              net,b[:,50],p[:,:,59:71].max(1),p[:,:,57].max(1)]
    err=1000*(b[:,44:47]-tr.target[cut+50:cut+201:50,:3])
    me=1000*(h[:,44:47]-tr.target[cut:cut+200,:3])
    tangent=me-np.outer(me@tr.axis,tr.axis)
    full=np.r_[rms(np.linalg.norm(me,axis=1)),rms(h[:,50]-tr.target[cut:cut+200,3]),
         rms(np.linalg.norm(tangent,axis=1)),max(h[:,57]),max(np.linalg.norm(h[:,18:24],axis=1)),h[:,71].sum(),
         rms(h[:,24:30],0),rms(h[:,32:38],0),h[:,59:71].max(0)]
    return dict(y=label,error=err,cmd=np.array(us),all=full)

def truth(seed,i,x,state):
    runs=[]
    for ix,(task,phase,side) in enumerate(ALL):
        tr=scenario(seed,i,task,side);obj=tr.arm()
        cut=SCHEDULE[task][phase]
        st=state["x"][ix],state["queue"][ix]
        for gain,c in it.product(GAINS,OPTIONS):
            y=action_roll(tr,obj,cut,st,x,ix,gain,c)
            if gain==.18 and c==0.:
                b=run_arm(tr,obj,cut,st,x,ix,1,0,2)
                for k in y:np.testing.assert_allclose(y[k],b[k],rtol=1.e-6,atol=1.e-6)
            runs.append(y)
    return {k:np.stack([a[k]for a in runs]).reshape(16,2,5,*runs[0][k].shape) for k in runs[0]}

def study_inputs(load_truth=False):
    legal=legal_arrays([dep(f"p{i}")for i in range(0,N,STEP)])
    if load_truth:return legal,read_runs([dep(f"t{i}")for i in range(0,N,STEP)])
    return legal

def score_study(out):
    x,y=study_inputs(True)
    tables=defaultdict(list);by={}
    for kind,v in it.product(VARIANTS,ALTS):
        name=kind+"_"+v
        folder=dep("m_"+name)
        for key,(rows,pr) in score(x,y,folder,name).items():
            tables[key].extend(rows)
            for label,a in pr.items():by[label+"_"+name]=a
    compares=[]
    for task,l,(name,j) in it.product(TASKS,(0,1),(("prediction",0),("prediction",2),("prediction",4),
                                          ("effects",0),("effects",2),("control",1))):
        if name=="prediction" and j==4 and task=="brake":continue
        prefix=f"{name}_{task}_{l}_"+dict(prediction="4",effects="0",control="track")[name]+"_"
        for variant in VARIANTS:
            for experiment,reference in (("pair","trace"),("trace","original")):
                test=variant+"_"+experiment
                base=variant+"_"+reference
                a=by[prefix+test][:,j]
                b=by[prefix+base][:,j]
                d=a-b
                compares.append(dict(task=task,law=GAINS[l],metric=dict(prediction={0:"q_mrad",2:"tau_Nm",4:"contact_N"},
                    effects={0:"action",2:"interaction"},control={1:"cost"})[name][j],
                    model=test,reference=base,n=len(d),mean=a.mean(),baseline=b.mean(),diff=d.mean(),
                    se=d.std(ddof=1)/np.sqrt(len(d)),lower=int((d<0).sum())))
    for r in compares:
        radius=student.ppf(1-.025/len(compares),r["n"]-1)*r["se"]
        r.update(lo=r["diff"]-radius,hi=r["diff"]+radius)
    export(out/"intervention.csv",compares)
    for k,v in tables.items():export(out/(k+".csv"),v)
    save(out/"by.npz",**by)
    result(dict(n=N,seed=ROOT,trials=N*160,tests=len(compares),gains=GAINS))

def plan():
    verify_graph("finetune",True)
    common=tuple(source_files())+SCRIPTS+(DIR/"finetune/summary/done.json",DIR/"finetune/manifest.json")
    tasks={f"p{i}":Task("mx_fork.py",("prefix",ROOT,i,i+STEP),files=common) for i in range(0,N,STEP)}
    pre=tuple(tasks)
    models=[]
    for k,v in it.product(VARIANTS,ALTS):
        key=f"m_{k}_{v}";models.append(key)
        tasks[key]=Task("mx_feedback.py",("infer",k,v),pre,gpu=4300)
    for i in range(0,N,STEP):
        tasks[f"t{i}"]=Task("mx_feedback.py",("truth",i),(f"p{i}",*models))
    tasks["summary"]=Task("mx_feedback.py",("score",),tuple(tasks))
    return tasks

if __name__=="__main__":
    p=Path(os.environ["MX_OUT"])
    if sys.argv[1]=="infer":
        setup(39081)
        data=study_inputs()
        q=[forecast(data,sys.argv[2],sys.argv[3],s)for s in SEEDS]
        save(p/"forecast.npz",**{k:np.stack([a[k]for a in q])for k in q[0]})
        result(dict(kind=sys.argv[2],version=sys.argv[3],n=N,seeds=list(SEEDS)))
    elif sys.argv[1]=="truth":
        i=int(sys.argv[2]);d=dep(f"p{i}")
        with np.load(d/"legal.npz")as a,np.load(d/"plant.npz")as b:
            legal={k:v for k,v in a.items()};state={k:v for k,v in b.items()}
        runs=[truth(ROOT,i+j,{k:x[j]for k,x in legal.items()},{k:x[j]for k,x in state.items()})for j in range(STEP)]
        save(p/"actual.npz",**{k:np.stack([x[k]for x in runs])for k in runs[0]})
        result(dict(n=STEP,checks=STEP*16))
    else:score_study(p)
