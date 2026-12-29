"""Constrained pressure planning with observed force and plausible future sensor perturbations."""
import json
from dx_contactplan import *
from scipy.stats import t as student

EPRESS=4017411
PX=192
PB=3
PCONTROL=READOUTS+("unscaled","guard","voters","resample2","resample4","all")
def check(first):
    values=[]
    for j in range(first,first+4):
        q=test_contact(4017403,j,C_MATERIALS[j%3])
        vals=np.r_[q["max_press"],q["cmd"],q["cost"][:4],q["errors"]]
        assert np.isfinite(vals).all()
        values.append(vals.tolist())
        plant.robot.cache_clear()
    result(dict(first=first,values=values))

def freeze_press(first,out):
    nets=get_contact_models()
    rows=[]
    for i in range(first,first+PB):
        h=common(EPRESS,i,0)
        f=C_DRIVER[i%4]
        for m in C_MATERIALS:
            tr=trial(EPRESS,i,f,m,shared=h)
            z,j=calibrate(tr)
            p,s,early=prefix_hold(tr,z,j)
            co=press_geo(p["ref"])
            policies=prepare_options(p,z,j,nets,co)
            assert tuple(policies)==PCONTROL
            v=pack(list(policies.values()))
            rows.append(dict(z=z,mode=j,**v))
        plant.robot.cache_clear()
        print(i,len(rows),flush=True)
    choices=pack(rows)
    assert abs(choices["action"]).max()<=.000701 and np.all(choices["action"][:,:,-8:]==0.)
    save(out/"policy.npz",**choices)
    result(dict(first=first,n=len(rows),labels_seen=False))

def run_press(first,out):
    v=dict(np.load(dep(f"p{first}")/"policy.npz"))
    records=[]
    for i in range(first,first+PB):
        h=common(EPRESS,i,0)
        for m in C_MATERIALS:
            tr=trial(EPRESS,i,C_DRIVER[i%4],m,shared=h)
            j=len(records)
            packet,s,early=prefix_hold(tr,v["z"][j],int(v["mode"][j]))
            a=np.vstack((QBASE[None],v["action"][j]))
            y=true_motion(tr,packet,s,early,a)
            records.append(y)
        plant.robot.cache_clear()
        print(i,len(records),flush=True)
    y=np.stack(records).reshape(PB,3,2,1+len(PCONTROL),40)
    assert np.isfinite(y).all()
    save(out/"performance.npz",y=y)
    result(dict(first=first,n=len(records)))

def summarize_control(y,controls,driver_group=True):
    n=len(y)
    rows=[];tests=[]
    for group in ("total",*C_MATERIALS,*C_DRIVER):
        if group=="total":a=y
        elif group in C_DRIVER:a=y[np.arange(n)%4==C_DRIVER.index(group)]
        else:
            j=C_MATERIALS.index(group);a=y[:,j:j+1]
        z=joint_contact(a,a[:,:,:,:1])
        stats={k:(v.any(2)if k in ("burden","over5")else v.all(2))for k,v in z.items()}
        changed=(abs(a-a[:,:,:,:1])>1.e-12).any((2,4))
        for j,k in enumerate(controls,1):
            delta=a[:,:,:,0]-a[:,:,:,j]
            slide=delta[:,:,:,1];ok=stats["joint"][:,:,j]
            counts={q:int(t[:,:,j].sum())for q,t in stats.items()}
            rows.append(dict(model=k,group=group,n=len(a),conditions=int(np.prod(ok.shape)),
                  changed=int(changed[:,:,j].sum()),**counts,above01N=int((ok&(slide.min(2)>.01)).sum()),
                  avg_slide_N=slide.mean(),avg_whole_N=delta[:,:,:,0].mean(),avg_xy_mm=delta[:,:,:,2].mean(),
                  min_slide_N=slide.min(),max_I_increase_A=-delta[:,:,:,28:34].min(),
                  max_torque_increase_Nm=-delta[:,:,:,34:40].min()))
        if group=="total"and driver_group:
            for a0,b0 in (("observer_pair","static"),("observer_pair","raw_pair"),("observer_pair","impulse"),
                          ("observer_pair","ridge"),("all","observer_pair"),("resample4","observer_pair"),
                          ("voters","observer_pair"),("guard","observer_pair")):
                for k,v in stats.items():
                    risk=v.astype(float).mean(1)
                    q=risk[:,1+controls.index(a0)]-risk[:,1+controls.index(b0)]
                    tests.append((dict(model=a0,base=b0,metric=k,n=len(q)),q))
    pairs=[]
    for record,u in tests:
        w=student.ppf(1.-.025/len(tests),len(u)-1)*u.std(ddof=1)/np.sqrt(len(u))
        pairs.append(dict(**record,difference=u.mean(),lo=u.mean()-w,hi=u.mean()+w,better=int(sum(u>0))))
    return rows,pairs

def gather_press(out):
    raw=np.stack([v for i in range(0,64,4) for v in json.loads((dep(f"g{i}")/"result.json").read_text())["values"]])
    y=np.concatenate([np.load(dep(f"r{i}")/"performance.npz")["y"]for i in range(0,PX,PB)])
    rows,pairs=summarize_control(y,PCONTROL)
    export(out/"controls.csv",rows)
    export(out/"pairs.csv",pairs)
    result(dict(seed=EPRESS,n=PX,models=PCONTROL,programs=C_DRIVER,materials=C_MATERIALS,pairs=len(pairs),
       units=("N","rad","N","N","mm","mm","relative_F","relative_xy","relative_rms","relative_peaks"),
       checks=len(raw),median=np.median(raw,0).tolist(),p95=np.quantile(raw,.95,axis=0).tolist(),maximum=raw.max(0).tolist()))
def plan():
    for g in ("dxmaterial","dxopportunity","dxtouchctl"):verify_graph(g,True)
    files=PPLAN+tuple(DIR/g/"summary/done.json"for g in ("dxmaterial","dxopportunity","dxtouchctl"))
    tests={f"g{i}":Task("mx_dxpress.py",("test",i),files=files)for i in range(0,64,4)}
    jobs=dict(tests)
    for i in range(0,PX,PB):
        jobs[f"p{i}"]=Task("mx_dxpress.py",("lock",i),tuple(tests))
        jobs[f"r{i}"]=Task("mx_dxpress.py",("execute",i),(f"p{i}",))
    jobs["summary"]=Task("mx_dxpress.py",("summary",),tuple(jobs))
    return jobs
if __name__=="__main__":
    a=sys.argv[1];out=Path(os.environ["MX_OUT"])
    if a=="summary":gather_press(out)
    elif a=="test":check(int(sys.argv[2]))
    elif a=="lock":freeze_press(int(sys.argv[2]),out)
    else:run_press(int(sys.argv[2]),out)
