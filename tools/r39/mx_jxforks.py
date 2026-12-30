"""Causal bank, then counterfactual feedback. Reveal neither the simulator nor post-cut packets to proposal code."""
import os,json,sys
from pathlib import Path
from scipy.stats import t as student
from mx_jxcal import ROLES
from jx_episode import sw_sample,load_control,init_law,init_world,run_stream,compute_bank,np,plant,ENV_FILES,JS_ROOT
from jx_control import STYLES
from dx_duet import save,pack
from dx_contactctl import joint_contact
from dx_servo import preference
from mx_flow import result,Task,dep,verify_graph
from base39 import export

F_COUNT=72
F_STEPS=2
F_OPTIONS=tuple((k,mode,False,False)for k in ROLES for mode in ("stay","stack"))+(
    ("fuse","nominal",False,False),("fuse","mean",False,False),("fuse","stack_nominal",False,False),
    ("fuse","stack",True,False),("fuse","stay",False,True),("fuse","stack",True,True),("fuse","stack",False,True),
    ("gru","nominal",False,False),("local","nominal",False,False))
def caption(spec):
    role,kind,masked,pulse=spec
    return role+"_"+kind+("_masked"if masked else "")+("_probe"if pulse else "")
F_NAMES=tuple(map(caption,F_OPTIONS))
F_BASE=("local_stay","gru_stay","fuse_stay","local_stack","gru_stack","linear_stay","fuse_stack_masked")
F_LINKS=(("fuse_stack","fuse_stay"),("fuse_stack","local_stay"),("fuse_stack","gru_stack"),
         ("fuse_stack","local_stack"),("fuse_stack","linear_stack"),("fuse_stack","plug_stack"),
         ("fuse_stack","fuse_stack_masked"),("fuse_stack_probe","fuse_stack_masked_probe"),
         ("fuse_stack_probe","fuse_stack"),("fuse_stack","fuse_nominal"),("fuse_stack","fuse_mean"),
         ("fuse_stack","fuse_stack_nominal"),("fuse_fx_stack","fuse_stack"),("fuse_fx_stack","gru_fx_stack"),
         ("gru_stack","gru_stay"),("local_stack","local_stay"),("gru_stack","gru_nominal"),("local_stack","local_nominal"))

def bank_prefix(sample,models,role,pulse):
    tr,z,j,sign=sample
    # Dummy environment before the independent change. No future simulator integration is required.
    env=init_world(sample,JS_ROOT,0,2)
    agent=init_law(sample,models[0],role,True,pulse)
    past=[]
    try:
        for t in range(20):
            y=env.sensed(t)
            if t==0:agent.start_step(y,tr["d"]["m0"],sign)
            cmd,_,_,_=agent.step(t,y)
            past.append(cmd)
            if t<19:env.advance(t,cmd)
    finally:env.reset_parameters()
    z0=agent.predict()
    table,perf,_,ms=compute_bank(z0,models[1][role],models[3])
    return table,np.stack(past),perf,ms

def designs(i,seed,models):
    sample=sw_sample(seed,i)
    rows=[]
    for role,pulse in [(k,False)for k in ROLES]+[("fuse",True)]:
        a,b,c,t=bank_prefix(sample,models,role,pulse)
        rows.append(dict(table=a,prefix=b,perf=c,ms=t))
    plant.robot.cache_clear()
    return pack(rows)

def execute(i,seed,models,bank):
    sample=sw_sample(seed,i)
    rows=[];check=0;calls=0
    for repeat in (0,1):
        for sub in (2,4):
            initial={};cache={};answers=[];ids=[];used=[]
            for arg in F_OPTIONS:
                role,style,hide,pulse=arg
                key=(role,pulse)
                slot=ROLES.index(role)if not pulse else len(ROLES)
                def run(edit):
                    return run_stream(sample,models,role,"stay",seed,i,repeat,sub,(np.zeros(64,bool),True),
                               fixed=edit,pulse=pulse,keep=True)
                if key not in initial:
                    a=run(None);initial[key]=a;calls+=1
                    if sub==2:np.testing.assert_array_equal(a["cmd"][:20],bank["prefix"][slot])
                base=initial[key]
                label=int(base["decision"][6]);ids.append(label)
                edit=bank["table"][slot,0 if hide else label,STYLES.index(style)]if style!="stay"else None
                if style=="stay"or abs(edit).max()<=1.e-10:
                    answers.append(base["y"]);used.append(False)
                else:
                    sig=key+(edit.tobytes(),)
                    if sig not in cache:
                        a=run(edit);calls+=1
                        assert a["decision"][6]==label
                        np.testing.assert_array_equal(a["evidence"],base["evidence"])
                        np.testing.assert_array_equal(a["cmd"][:25],base["cmd"][:25])
                        cache[sig]=a["y"];check+=1
                    answers.append(cache[sig]);used.append(True)
            rows.append(dict(y=np.stack(answers),label=np.array(ids),issued=np.array(used)))
    plant.robot.cache_clear()
    z={k:v.reshape(2,2,*v.shape[1:])for k,v in pack(rows).items()}
    np.testing.assert_array_equal(z["label"][0],z["label"][1])
    return dict(z,checks=check,runs=calls)

def block(first,out,pr):
    models=load_control(ROLES);rows=[]
    if not pr:buf=dict(np.load(dep(f"d{first}")/"design.npz"))
    for j in range(F_STEPS):
        i=j+first
        if pr:q=designs(i,JS_ROOT,models)
        else:q=execute(i,JS_ROOT,models,{k:v[j]for k,v in buf.items()})
        print(i,flush=True);rows.append(q)
    v=pack(rows)
    assert all(np.isfinite(d).all()for d in v.values())
    save(out/("design.npz"if pr else "trials.npz"),**v)
    result(dict(first=first,n=F_STEPS))

def summary(out):
    blocks=[dict(np.load(dep(f"t{i}")/"trials.npz"))for i in range(0,F_COUNT,F_STEPS)]
    get=lambda key:np.concatenate([d[key]for d in blocks])
    y=get("y");ids=get("label");used=get("issued")
    assert y.shape==(F_COUNT,2,2,len(F_NAMES),41)
    records=[];tests=[];pairs=[]
    for tag,idx in (("all",np.arange(F_COUNT)),("new_family",np.flatnonzero(np.arange(F_COUNT)%4>=2))):
        s=y[idx];effect={};real=(idx//12%3)[:,None,None]
        for j,key in enumerate(F_NAMES):
            v=s[:,:,:,j]
            basic=v[...,:40]
            common=joint_contact(basic,s[:,:,:,F_NAMES.index("fuse_stay"),:40])
            effect[key]=np.column_stack((common["joint"].all(2).mean(1),common["burden"].any(2).mean(1),
                       *[v[...,col].mean((1,2))for col in (0,1,3,4,40)]))
            for name in F_BASE:
                ref=s[:,:,:,F_NAMES.index(name),:40]
                marks=joint_contact(basic,ref)
                flag={label:int(x.any(2).sum())if label in ("over5","burden")else int(x.all(2).sum())for label,x in marks.items()}
                q=marks["joint"].all(2)
                records.append(dict(group=tag,method=key,reference=name,n=len(v),conditions=q.size,
                       issued=int(used[idx,:,:,j].all((1,2)).sum()),identified=int((ids[idx,:,:,j]==real).all((1,2)).sum()),
                       **flag,repeat=int(q.all(1).sum()),large=int((q&((basic-ref)[...,1]<-.01).all(2)).sum()),
                       full_N=v[...,0].mean(),slide_N=v[...,1].mean(),xy_mm=v[...,3].mean(),peak_N=v[...,4].mean(),
                       instant_N=v[...,40].mean(),cost=preference(basic).mean()))
        for a,b in F_LINKS:
            for j,metric in enumerate(("joint_vs_fuse","burden_vs_fuse","full_N","slide_N","xy_mm","peak_N","instant_N")):
                tests.append((dict(group=tag,method=a,reference=b,metric=metric),(effect[a]-effect[b])[:,j]))
    for row,v in tests:
        h=student.ppf(1.-.025/len(tests),len(v)-1)*v.std(ddof=1)/np.sqrt(len(v))
        pairs.append(dict(**row,n=len(v),delta=v.mean(),lo=v.mean()-h,hi=v.mean()+h,lower=int((v<0).sum())))
    export(out/"control.csv",records);export(out/"pairs.csv",pairs)
    result(dict(root=JS_ROOT,n=len(y),methods=F_NAMES,tests=len(tests),executions=int(get("runs").sum()),
           logical=int(np.prod(y.shape[:-1])),prefix_matches=int(get("checks").sum())))

def plan():
    verify_graph("jxcal2",True)
    jobs={f"d{i}":Task("mx_jxforks.py",("design",i),files=ENV_FILES)for i in range(0,F_COUNT,F_STEPS)}
    for i in range(0,F_COUNT,F_STEPS):
        jobs[f"t{i}"]=Task("mx_jxforks.py",("verify",i),(f"d{i}",))
    jobs["summary"]=Task("mx_jxforks.py",("summary",),tuple(jobs))
    return jobs
if __name__=="__main__":
    key=sys.argv[1];out=Path(os.environ["MX_OUT"])
    if key=="summary":summary(out)
    else:block(int(sys.argv[2]),out,key=="design")
