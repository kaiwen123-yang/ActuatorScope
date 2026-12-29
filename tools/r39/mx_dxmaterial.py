"""Convert estimated force into surface hypotheses. Compare actual responses on a fresh task root."""
from dx_contactbelief import *
from mx_dxtouchctl import get_models
import json
from scipy.stats import t as student
M_SEED=4017311
M_TOTAL=192
M_STEP=4

def sealed(first,out):
    models=get_models(verify(DIR/"dxtouchctl/weights"))
    bundle=[]
    for i in range(first,first+M_STEP):
        h=common(M_SEED,i,0)
        f=C_DRIVER[i%4]
        for m in C_MATERIALS:
            tr,z,j,d,s,early,w=full_prefix(M_SEED,i,f,m,models,h)
            a,b=check_consequences(d,w)
            u=np.stack([w[q]["model"]for q in READOUTS])
            r=np.stack([w[q]["spread"]for q in READOUTS])
            bundle.append(dict(z=z,j=j,estimates=u,spread=r,trace=a,forecast=b,
                        active=np.array([w[q]["active"]for q in READOUTS])))
        plant.robot.cache_clear()
        print(i,len(bundle),flush=True)
    d=pack(bundle)
    assert all(np.isfinite(a).all()for a in d.values())
    save(out/"predicted.npz",**d)
    result(dict(first=first,n=len(bundle)))

def actuals(first,out):
    with np.load(dep(f"a{first}")/"predicted.npz")as f:r=dict(f)
    tables=[];params=[]
    for i in range(first,first+M_STEP):
        h=common(M_SEED,i,0)
        family=C_DRIVER[i%4]
        for m in C_MATERIALS:
            index=len(tables)
            tr=trial(M_SEED,i,family,m,shared=h)
            pkt,s,early=prefix_hold(tr,r["z"][index],int(r["j"][index]))
            trace,y=observed_output(tr,pkt,s)
            future=r["trace"][index]-trace
            act=r["forecast"][index]-y
            delta=act[:,1:]-act[:,:1]
            e=tr["real"][0]
            meta=r["estimates"][index]
            decision=np.argmin(abs(r["forecast"][index]-2.),axis=1)
            err=abs(y[decision]-2.)
            f=(meta[:,0]-e[2])*1.e3
            new=np.column_stack((abs(f),abs(meta[:,1]-e[3]),rms(future[:,:4],1),rms(future[:,:26],1),
                rms(future,1),rms(act,1),rms(delta,1),err,err-min(abs(y-2.)),decision!=0,r["active"][index]))
            tables.append(new)
            params.append(np.r_[e[2:9],y])
        plant.robot.cache_clear()
    save(out/"errors.npz",rows=np.stack(tables),env=np.stack(params))
    result(dict(first=first,n=len(tables)))

def group_stats(out):
    metric=("plane_mm","nominal_k_abs_N_m","first_four_N","slide_N","remaining_N","fork_N","effect_N",
            "chosen_N","regret_N","change_rate","observed_contacts")
    ts=np.concatenate([np.load(dep(f"b{s}")/"errors.npz")["rows"]for s in range(0,M_TOTAL,M_STEP)])
    ts=ts.reshape(M_TOTAL,3,len(READOUTS),len(metric))
    rows=[];contrasts=[]
    for g in ("all",*C_MATERIALS,*C_DRIVER):
        if g=="all":part=ts.mean(1)
        elif g in C_MATERIALS:part=ts[:,C_MATERIALS.index(g)]
        else:part=ts[np.arange(M_TOTAL)%4==C_DRIVER.index(g)].mean(1)
        for j,name in enumerate(READOUTS):
            rows.append(dict(group=g,model=name,n=len(part),**dict(zip(metric,part[:,j].mean(0)))))
        for a,b in (("observer_pair","raw_pair"),("observer_pair","ridge"),("observer_pair","impulse"),
                    ("observer_pair","nominal"),("observer_pair","static")):
            for e in (0,2,3,4,5,6,7):
                change=part[:,READOUTS.index(a),e]-part[:,READOUTS.index(b),e]
                contrasts.append((dict(group=g,candidate=a,base=b,metric=metric[e]),change))
    pairs=[]
    for q,d in contrasts:
        r=student.ppf(1.-.025/len(contrasts),len(d)-1)*d.std(ddof=1)/np.sqrt(len(d))
        pairs.append(dict(**q,n=len(d),mean=d.mean(),low=d.mean()-r,high=d.mean()+r,better=int(sum(d<0))))
    export(out/"material.csv",rows)
    export(out/"pairs.csv",pairs)
    result(dict(seed=M_SEED,n=M_TOTAL,materials=C_MATERIALS,drivers=C_DRIVER,candidates=READOUTS,
                hypotheses=len(grid()[0]),latest_ms=950,first_edit_ms=1000,paired=len(pairs)))

def plan():
    verify(DIR/"dxtouchctl/weights")
    jobs={}
    for i in range(0,M_TOTAL,M_STEP):
        jobs[f"a{i}"]=Task("mx_dxmaterial.py",("lock",i),files=SFITFILES)
        jobs[f"b{i}"]=Task("mx_dxmaterial.py",("eval",i),(f"a{i}",))
    jobs["summary"]=Task("mx_dxmaterial.py",("summary",),tuple(jobs))
    return jobs
if __name__=="__main__":
    act=sys.argv[1];out=Path(os.environ["MX_OUT"])
    if act=="summary":group_stats(out)
    else:{"lock":sealed,"eval":actuals}[act](int(sys.argv[2]),out)
