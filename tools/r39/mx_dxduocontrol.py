"""Equal low-level feedback gains. All variants run on their own causal outcomes and both integration grids."""
from dx_duocontrol import *
TRIAL_SEED=4018611
N_DCTRL=96
STEP_DCTRL=2
PAIRS_C=(
    ("gate_linked__feedback","static__static"),("gate_linked__feedback","physical__feedback"),
    ("gate_linked__feedback","ridge__feedback"),("gate_linked__feedback","ridge_split__feedback"),
    ("gate_linked__feedback","plain__feedback"),("gate_linked__feedback","bias__feedback"),
    ("gate_linked__feedback","filter__feedback"),("gate_linked__feedback","gate_features__feedback"),
    ("gate_linked__feedback","gate_free__feedback"),("gate_pair__feedback","gate_features__feedback"),
    ("gate_linked__action","static__static"),("gate_linked__action","physical__action"),
    ("gate_linked__action","ridge_split__action"),("gate_linked__action","gate_pair__action"),
    ("gate_linked__action","gate_free__action"),("gate_linked__action","gate_linked__feedback"),
    ("gate_pair__action","gate_features__action"),("gate_linked__guard","gate_linked__action"),
    ("gate_linked__slope","physical__slope"),("gate_linked__slope","gate_linked__action"),
    ("gate_linked__scale","gate_linked__feedback"),("gate_linked__scale","local__scale"),
    ("gate_linked__scale","latent__scale"),("gate_linked__preview","gate_linked__feedback"),
    ("gate_linked__preview","physical__preview"))
def initialize_d(i,seed=TRIAL_SEED):
    spec=sample_setup(seed,i,"test")
    tr=trial(seed,i,spec["program"],spec["surface"],strength=2.)
    coeff,j=calibrate(tr)
    return tr,coeff,j

def parity_d(out):
    models=load_cpu(verify(DIR/"dxduocpu/weights"))
    checks=[];clip=0
    for i in range(8):
        tr,z,j=initialize_d(i,TRIAL_SEED-1)
        c=perturbation(tr,TRIAL_SEED-1,i,"steady","test")
        for method,old in ((("static","static"),"static"),(("physical","feedback"),"impulse")):
            y,v=test_loop_d(tr,z,j,models,method,BASE_GAINS,c,record=True)
            x,u=integrate_servo(tr,z,j,{},old,BASE_GAINS,save_all=True)
            checks.append(max(abs(x[:12]-y[:12]).max(),abs(x[13:]-y[13:]).max(),abs(u[-1]-v[-1]).max()))
        altered=perturbation(tr,TRIAL_SEED-1,i,"servo","test")
        for method in (("gate_linked","feedback"),("gate_linked","action"),("gate_linked","scale")):
            y,v=test_loop_d(tr,z,j,models,method,BASE_GAINS,c,record=True)
            w,r=test_loop_d(tr,z,j,models,method,BASE_GAINS,altered,record=True)
            n=altered["start"]+2
            np.testing.assert_array_equal(v[-1][:n],r[-1][:n])
            clip+=1
        plant.robot.cache_clear()
    assert max(checks)<1.e-8
    result(dict(checks=len(checks),prefix=clip,maxerr=max(checks)))

def actual_d(first,out):
    models=load_cpu(verify(DIR/"dxduocpu/weights"))
    values=[]
    for i in range(first,first+STEP_DCTRL):
        tr,z,j=initialize_d(i)
        for name in CASES_D:
            c=perturbation(tr,TRIAL_SEED,i,name,"test")
            for sub in (2,4):
                q=[test_loop_d(tr,z,j,models,m,BASE_GAINS,c,sub)for m in CHOICES]
                values.append(np.stack(q))
            print(i,name,flush=True)
        plant.robot.cache_clear()
    y=np.stack(values).reshape(STEP_DCTRL,len(CASES_D),2,len(CHOICES),40)
    assert np.isfinite(y).all()
    save(out/"evaluated.npz",y=y)
    result(dict(first=first,n=STEP_DCTRL,tests=int(np.prod(y.shape[:-1]))))

def groups_d(y):
    idx=np.arange(len(y))
    for j,name in enumerate(CASES_D):yield name,y[:,j:j+1]
    yield "all",y
    keep=[j for j,k in enumerate(CASES_D)if k!="missing"]
    yield "with_surface",y[:,keep]
    yield "hard_shift",y[:,[1,2,3,6,8]]
    yield "electrical",y[:,2:4]
    yield "common_drive",y[idx%4<2]
    yield "new_drive",y[idx%4>=2]
    yield "both",y[(idx%4>=2)&((idx//4)%2==1)]

def full_table(y,names,base):
    results=[]
    for group,v in groups_d(y):
        b=v[:,:,:,names.index(base)]
        for j,method in enumerate(names):
            a=v[:,:,:,j]
            tests=joint_contact(a,b)
            c={k:int(f.any(2).sum())if k in ("burden","over5")else int(f.all(2).sum())for k,f in tests.items()}
            results.append(dict(group=group,method=method,baseline=base,n=len(v),conditions=len(v)*v.shape[1],
                     **c,joint5=int((tests["task"]&~tests["over5"]).all(2).sum()),
                     changed=int((a[...,12]>0.).any(2).sum()),
                     **dict(zip(NAMES_C,a.mean((0,1,2))[:16])),utility=preference(a).mean(),
                     max_I=(a[...,28:34]-b[...,28:34]).max(),max_T=(a[...,34:40]-b[...,34:40]).max(),
                     max_peak=a[...,4].max(),max_release=a[...,5].max(),density_gap=abs(a[:,:,0,0]-a[:,:,1,0]).max()))
    return results

def intervals_c(y,names,pairs):
    family=[];lines=[]
    for group,v in groups_d(y):
        if group not in ("all","with_surface","steady","electrical","servo","mixture","varying","both"):continue
        for name,other in pairs:
            a,b=(v[:,:,:,names.index(k)]for k in (name,other))
            for index in (0,1,3,4,5,7,-1):
                s=preference(a)-preference(b)if index==-1 else (a-b)[...,index]
                family.append((dict(method=name,base=other,group=group,metric="utility"if index<0 else NAMES_C[index]),s.mean((1,2))))
    for m,d in family:
        r=student.ppf(1.-.025/len(family),len(d)-1)*d.std(ddof=1)/np.sqrt(len(d))
        lines.append(dict(**m,n=len(d),delta=d.mean(),lo=d.mean()-r,hi=d.mean()+r,lower=int(sum(d<0.))))
    return lines

def review_d(out):
    y=np.concatenate([np.load(dep(f"p{i}")/"evaluated.npz")["y"]for i in range(0,N_DCTRL,STEP_DCTRL)])
    t=intervals_c(y,METHOD_NAMES,PAIRS_C)
    export(out/"all.csv",full_table(y,METHOD_NAMES,METHOD_NAMES[0]))
    export(out/"contrasts.csv",t)
    result(dict(seed=TRIAL_SEED,n=N_DCTRL,methods=METHOD_NAMES,cases=CASES_D,integrations=[2,4],
             tests=int(np.prod(y.shape[:-1])),shared_gains=BASE_GAINS,
             parity=json.loads((dep("parity")/"result.json").read_text()),comparisons=len(t)))

def plan():
    verify_graph("dxduocpu",True)
    jobs={"parity":Task("mx_dxduocontrol.py",("parity",),files=HFILES)}
    for i in range(0,N_DCTRL,STEP_DCTRL):jobs[f"p{i}"]=Task("mx_dxduocontrol.py",(i,),("parity",))
    jobs["summary"]=Task("mx_dxduocontrol.py",("summary",),tuple(jobs))
    return jobs
if __name__=="__main__":
    op=sys.argv[1];out=Path(os.environ["MX_OUT"])
    if op=="parity":parity_d(out)
    elif op=="summary":review_d(out)
    else:actual_d(int(op),out)
