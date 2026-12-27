"""Retrospective free-motion penalty for R39R5. Same held axes, clock, sign and step order."""
from base39 import *
import torch as t
from omx39 import Scalar,UPDATES,SIZE,AXES,TRIALS,split,part,target,features,subset,slopes,inverse
import omx39 as old
from latent_train38 import save_torch
from omx_score39 import score
from jobs39 import job,run

ROOT=OUT/"quiet"
ROOT.mkdir(exist_ok=True)
WEIGHTS={"zero_weight":0.,"p01":.1,"p05":.5,"p10":1.,"p40":4.}


def names(axis,key,s):
    f=ROOT/f"{axis}_{key}_{s}.npz"
    return [f,f.with_suffix(".json"),f.with_suffix(".pt")]


def balance(pred,ref,y,group):
    assert pred.shape==y.shape==ref.shape
    z=[]
    for j in sorted(np.unique(group)):
        use=group==j
        amp=np.linalg.norm(ref[use],axis=1)
        z.append([np.linalg.norm(pred[use]-y[use])/np.sqrt(use.sum()),
                  np.sqrt(np.mean(amp**2)),(amp>1.).mean()])
    return np.mean(z,0)


def training(axis,key,s):
    t.manual_seed(s)
    t.set_num_threads(1)
    t.use_deterministic_algorithms(True)
    train,tests,y,mean,std,x=split(axis)
    J=train["J"]
    tau=np.einsum("nca,nc->na",J,y)
    xi=features(train["x"])[...,0]-mean[...,0]
    xi0=features(train["free"])[...,0]-mean[...,0]
    fixed=balance(inverse(train["P"],slopes.slope(xi,tau,xi,True,True)),
          inverse(train["Pfree"],slopes.slope(xi,tau,xi0,True,True)),y,train["id"])
    net=Scalar("both")
    opt=t.optim.AdamW(net.parameters(),lr=.002,weight_decay=.002)
    clock=t.optim.lr_scheduler.CosineAnnealingLR(opt,UPDATES,eta_min=.0001)
    make=lambda a:t.from_numpy(np.ascontiguousarray(a,"f"))
    X=make(x).clamp(-8,8)
    X0=make((features(train["free"])-mean)/std).clamp(-8,8)
    T,F=make(tau),make(y)
    P,P0=make(train["P"]),make(train["Pfree"])
    weights=1./np.bincount(train["id"])[train["id"]]
    schedule=np.random.default_rng(s+ord(axis)).choice(len(X),size=(UPDATES,SIZE),p=weights/weights.sum())
    for ix in t.from_numpy(schedule):
        opt.zero_grad(set_to_none=True)
        force,moment=net(X[ix],P[ix])
        cost=((force-F[ix])/2.).square().mean()+((moment-T[ix])/.3).square().mean()
        if WEIGHTS[key]:
            free,_=net(X0[ix],P0[ix])
            cost=cost+WEIGHTS[key]*(free/2.).square().mean()
        cost.backward()
        t.nn.utils.clip_grad_norm_(net.parameters(),3.)
        opt.step()
        clock.step()
    net.eval()
    f,r,w=names(axis,key,s)
    save_torch(w,net.state_dict())
    outputs={}
    with t.inference_mode():
        fit=balance(net(X,P)[0].numpy(),net(X0,P0)[0].numpy(),y,train["id"])
        for tag,v in zip(TRIALS,tests,strict=True):
            for side,signal,jac in [("contact","x","P"),("reference","free","Pfree")]:
                a=make((features(v[signal])-mean)/std).clamp(-8,8)
                outputs[tag+"_"+side]=net(a,make(v[jac]))[0].numpy()
    if key=="zero_weight":
        prior=load(old.files(axis,"both",s)[0])
        for name,estimate in outputs.items():
            np.testing.assert_array_equal(estimate,prior[name+"_nn_both"])
    save(f,**outputs)
    write(r,dict(axis=axis,key=key,weight=WEIGHTS[key],seed=s,case=fit.tolist(),fixed=fixed.tolist(),
                 output=sha(f),weights=sha(w),source=signed(__file__,old.__file__)))
    print(axis,key,s,*fit,flush=True)


def choose():
    log=[]
    mapping={}
    for a in AXES:
        good=[]
        for key in WEIGHTS:
            train=[]
            for s in SEEDS:
                f,r,w=names(a,key,s)
                sig=read(r)
                assert sig["output"]==sha(f) and sig["weights"]==sha(w)
                train.append(sig["case"])
                base=sig["fixed"]
            mean=np.mean(train,axis=0)
            eligible=(mean[1]<=base[1])and(mean[2]<=base[2])
            if eligible:
                good.append((mean[0],key))
            log.append(dict(axis=a,rule=key,coefficient=WEIGHTS[key],train_rms=mean[0],
                         train_free=mean[1],train_over=mean[2],base_rms=base[0],base_free=base[1],
                         base_over=base[2],eligible=int(eligible)))
        mapping[a]=min(good)[1] if good else "fixed"
    export(ROOT/"quiet_choice.csv",log)
    write(ROOT/"quiet_selection.json",dict(selected=mapping,source=sha(__file__),trials=sha(ROOT/"quiet_choice.csv")))
    print(mapping,flush=True)


def evaluate():
    selected=read(ROOT/"quiet_selection.json")["selected"]
    prior={(r["panel"],r["axis"],int(r["record"]),r["model"]):r for r in table(DOC/"omx_records.csv")}
    detailed=[]
    for axis in AXES:
        inputs={(k,s):load(names(axis,k,s)[0])for k in WEIGHTS for s in SEEDS}
        for panel,sub in zip(TRIALS,("train","validation"),strict=True):
            d=part(sub)
            which=d["axis"]==axis
            ids=d["id"][which]
            y=target(sub)[which]
            for j in np.unique(ids):
                key=(panel,axis,int(j))
                mask=ids==j
                base=prior[(*key,"free_mean")]
                for rule in (*WEIGHTS,"selected","fixed","linear"):
                    method=selected[axis]if rule=="selected"else rule
                    columns=("rms_N","free_pred_rms_N","free_fraction_over1","peak_abs_N","amplitude_rms_N")
                    if method in ("fixed","linear"):
                        b=base if method=="fixed"else prior[(*key,"history_torque")]
                        v={k:float(b[k])for k in columns}
                    else:
                        results=[]
                        for s in SEEDS:
                            ref=inputs[method,s]
                            results.append(score(y[mask],ref[panel+"_contact"][mask],ref[panel+"_reference"][mask]))
                        v={k:np.mean([p[k]for p in results])for k in columns}
                    detailed.append(dict(panel=panel,axis=axis,record=int(j),method=rule,applied=method,
                        delta_N=v["rms_N"]-float(base["rms_N"]),**v))
    export(ROOT/"quiet_rows.csv",detailed)
    rows=[]
    for panel in TRIALS:
        for kind in ("all",*AXES):
            for key in (*WEIGHTS,"selected","fixed","linear"):
                items=[r for r in detailed if r["panel"]==panel and r["method"]==key and (kind=="all"or kind==r["axis"])]
                diff=np.array([r["delta_N"]for r in items])
                rows.append(dict(panel=panel,axis=kind,method=key,records=len(items),
                    **{k:np.mean([r[k]for r in items])for k in columns},
                    better=int((diff< -1.e-10).sum()),worst_N=diff.max()))
    export(ROOT/"quiet_summary.csv",rows)
    print(len(detailed),len(rows),flush=True)


def graph():
    deps=[]
    for a in AXES:
        for key in WEIGHTS:
            for seed in SEEDS:
                k=f"{a}_{key}_{seed}"
                deps.append(k)
                yield job(k,["quiet39.py",a,key,seed],names(a,key,seed),sources=[Path(old.__file__)],
                   inputs=[old.R/"locked.json"])
    yield job("freeze",["quiet39.py","choose"],[ROOT/"quiet_choice.csv",ROOT/"quiet_selection.json"],deps=deps)
    yield job("score",["quiet39.py","evaluate"],[ROOT/"quiet_rows.csv",ROOT/"quiet_summary.csv"],deps=["freeze"],
        sources=[SRC/"omx_score39.py",DOC/"omx_records.csv"])


if __name__=="__main__":
    arg=sys.argv[1]
    if arg=="queue":
        run("quiet",graph(),dict(cpu=6,gpu=1),check="--check" in sys.argv)
    elif arg=="choose":
        choose()
    elif arg=="evaluate":
        evaluate()
    else:
        training(arg,sys.argv[2],int(sys.argv[3]))
