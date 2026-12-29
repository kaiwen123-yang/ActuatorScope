"""Direct P3 comparison with fresh feedback, two integration densities, no external measured force.
The first training seed is preselected, not selected on the check split.
"""
import json
from scipy.stats import t as student
from dx_contactctl import *
CTROOT=4017104
CTN=256
CTCH=4
FIRST=40701

def extract(out):
    from dx_touchlearn import setup,load_touch,torch
    setup(FIRST)
    folder=verify(DIR/"dxtouchscore/ridge")
    z=dict(np.load(folder/"ridge.npz"))
    save(out/"ridge.npz",**z)
    data=verify(DIR/"dxtouch/check0")
    with np.load(data/"legal.npz")as f:d={k:v[:8].reshape(-1,*v.shape[2:])for k,v in f.items()}
    worst={}
    for name in LEARN_CTL[:-1]:
        model=load_touch(name,FIRST)
        w={k:t.numpy()for k,t in model.state_dict().items()}
        save(out/(name+".npz"),**w)
        with torch.no_grad():
            y,posts,_,tare=model(**{k:torch.as_tensor(v)for k,v in d.items()})
        diff=0.
        for b in range(len(y)):
            machine=DirectNet(name,w)
            for k in range(LC):
                x=d["x"][b,k]
                amps=tare[b,0].numpy()/plant.KT+.5*x[12:18]
                a,p=machine.forward(x,d["prior"][b,k],d["baseline"][b,k],np.r_[np.zeros(6),amps])
                diff=max(diff,float(abs(a-y[b,k].numpy()).max()),float(abs(p-posts[b,k].numpy()).max()))
        assert diff<5.e-5,(name,diff)
        worst[name]=diff
    result(dict(seed=FIRST,max_error=worst,rows=len(y)*LC))

def get_models(folder):
    return {k:dict(np.load(folder/(k+".npz")))for k in LEARN_CTL}

def verify_stream(i):
    h,s,law=motion_info(CTROOT,i,"check")
    tr=trial(CTROOT,i,law,"linear",shared=h,strength=s)
    p=verify(DIR/"dxtouch/check0",False)
    with np.load(p/"identified.npz")as data:z,j=data["z"][i],int(data["mode"][i])
    a=trajectory(tr,z,j,"static",{})
    with np.load(p/"targets.npz")as f:
        e=abs(a[0][::50,50]-f["y"][i,0,:,0]).max()
        assert e<2.e-5
    return e

def perform(first,out):
    models=get_models(dep("weights"))
    folder=verify(DIR/"dxtouch"/f"check{first//32*32}",False)
    with np.load(folder/"identified.npz")as v:coef=dict(v)
    metrics0=[];chosen=[]
    for i in range(first,first+CTCH):
        z,j=coef["z"][i%32],int(coef["mode"][i%32])
        h,s,f=motion_info(CTROOT,i,"check")
        for material in C_MATERIALS:
            tr=trial(CTROOT,i,f,material,shared=h,strength=s)
            for sub in (2,4):
                tr["sim"].sub=sub
                measures=[];options=[]
                for key in ALL_CTL:
                    r=trajectory(tr,z,j,key,models)
                    measures.append(evaluate_contact(tr["ref"],r))
                    options.append(r[3][list(MOMENTS)])
                    if key=="static":baseline=r[4]
                    if key in ACTION_CTL:
                        # Current selection changes the following four periods, never the current one.
                        np.testing.assert_allclose(r[4][:MOMENTS[0]+1],baseline[:MOMENTS[0]+1],atol=1.e-12,rtol=0.)
                metrics0.append(np.stack(measures));chosen.append(np.stack(options))
        plant.robot.cache_clear()
        print(i,len(metrics0),flush=True)
    shape=(CTCH,len(C_MATERIALS),2,len(ALL_CTL))
    data=np.stack(metrics0).reshape(*shape,40)
    acts=np.stack(chosen).reshape(*shape,len(MOMENTS))
    save(out/"closed.npz",metrics=data,action=acts)
    result(dict(first=first,n=CTCH,conditions=len(C_MATERIALS),trials=int(np.prod(shape))))

def group_mask(a):
    idx=np.arange(CTN)
    for j,label in enumerate(("same","new_drive","new_surface","both")):
        v=a[(idx%4>=2)==bool(j%2)]
        yield label,v[:,2:3]if j>=2 else v[:,:2]
    yield "all",a
    for k,f in enumerate(C_DRIVER):yield f,a[idx%4==k]
    for j,f in enumerate(C_MATERIALS):yield f,a[:,j:j+1]

def collect_ctl(out):
    arrays=[dict(np.load(dep(f"p{i}")/"closed.npz"))for i in range(0,CTN,CTCH)]
    data=np.concatenate([a["metrics"]for a in arrays])
    shifted=np.concatenate([a["action"]for a in arrays])
    assert data.shape==(CTN,3,2,len(ALL_CTL),40)
    words=[];comparisons=[]
    for group,arr in group_mask(data):
        for j,name in enumerate(ALL_CTL):
            ref="delay_static"if name in LAG_CTL else "static"
            v=arr[:,:,:,j];b=arr[:,:,:,ALL_CTL.index(ref)]
            measures=joint_contact(v,b)
            decision={k:int(np.sum(y.all(2)if k not in ("burden","over5")else y.any(2)))for k,y in measures.items()}
            vals=v.mean((0,1,2))
            row=dict(group=group,policy=name,base=ref,parents=len(v),conditions=len(v)*v.shape[1],
                changed=int(np.sum((abs(v-b)>1e-10).any((2,3)))),**decision,**dict(zip(NAMES_C,vals[:16])),
                worst_peak=float(v[...,4].max()),worst_release=float(v[...,5].max()),
                current_peak_delta=float((v[...,28:34]-b[...,28:34]).max()),
                shaft_peak_delta=float((v[...,34:40]-b[...,34:40]).max()))
            if name=="none":row["estimated_all_N"]=row["estimated_slide_N"]=""
            words.append(row)
    pairs=(("observer_pair","raw_pair"),("observer_pair","gravity"),("observer_pair","static"),
           ("observer_pair","observer"),("observer_pair","impulse"),("observer_pair","ridge"),
           ("choose_neural","static"),("choose_guard","static"),("choose_neural","choose_raw"),
           ("delay_neural","delay_static"),("delay_neural","delay_raw"),("delay_neural","delay_impulse"))
    for group,a in group_mask(data):
        if group not in ("same","new_drive","new_surface","both","all"):continue
        for k,ref in pairs:
            deltas=(a[:,:,:,ALL_CTL.index(k)]-a[:,:,:,ALL_CTL.index(ref)]).mean((1,2))
            for j in (0,1,2,3,4,7,8):
                comparisons.append((dict(group=group,method=k,ref=ref,metric=NAMES_C[j]),deltas[:,j]))
    table=[]
    for row,x in comparisons:
        h=student.ppf(1.-.025/len(comparisons),len(x)-1)*x.std(ddof=1)/np.sqrt(len(x))
        table.append(dict(**row,parents=len(x),difference=x.mean(),lo=x.mean()-h,hi=x.mean()+h,better=int(sum(x<0))))
    export(out/"control.csv",words)
    export(out/"pairs.csv",table)
    result(dict(seed=CTROOT,n=CTN,training=FIRST,controllers=ALL_CTL,shape=data.shape,comparisons=len(table),
                max_density_error_N=float(abs(data[:,:,0,:,1]-data[:,:,1,:,1]).max()),
                action_disagreements=int((shifted[:,:,0]!=shifted[:,:,1]).sum()),
                trials=int(np.prod(data.shape[:-1]))))

def plan():
    for g in ("dxtouchscore","dxtouch","dxtouchfit"):verify_graph(g,True)
    jobs={"weights":Task("mx_dxtouchctl.py",("net",),files=CLOSE_FILES)}
    jobs["check"]=Task("mx_dxtouchctl.py",("test",),("weights",))
    for i in range(0,CTN,CTCH):
        jobs[f"p{i}"]=Task("mx_dxtouchctl.py",(i,),("weights","check"))
    jobs["summary"]=Task("mx_dxtouchctl.py",("summary",),tuple(jobs))
    return jobs
if __name__=="__main__":
    k=sys.argv[1];out=Path(os.environ["MX_OUT"])
    if k=="net":extract(out)
    elif k=="test":result(dict(worst=max(float(verify_stream(i))for i in range(8))))
    elif k=="summary":collect_ctl(out)
    else:perform(int(k),out)
