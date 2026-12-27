"""Geometry-conditioned innovations on six measured joints. Estimator emits before assimilation."""
from base39 import *
import torch as t
from torch.nn import functional as fun
import arm_data39 as geo
from arm_data39 import prior, R

PROJECTS=("pose","configuration","other","gravity","motor","mechanics","wrong","lag2")
OPTIONS=("local","prior_all","local_ridge","recent",*[k+"_"+w for k in PROJECTS for w in ("fixed","check","late")])
FAMILIES=tuple(["all",*map(str,prior.signals("validation")[3])])


def panel(part):
    a=R/f"{part}.npz"
    b=geo.read(R/"geometry.json")
    assert b["old"]==prior.signature() and b["records"][part]["output"]==sha(a)
    aux=load(a)
    x,y,rec,f=prior.signals(part)
    np.testing.assert_array_equal(rec,aux["rec"])
    assert np.array_equal(f,FAMILIES[1:])if part=="validation"else len(f)==96
    return dict(x=x,y=y,rec=rec,family=f[rec],**{k:v for k,v in aux.items()if k!="rec"})


def subset(d,take):
    return {k:v[take]for k,v in d.items()}


def descriptor(d,j):
    a=d["derived"].astype("d")
    roster=np.arange(6)!=j
    x=d["x"].reshape(-1,6,88)
    both=a[:,j]
    sub=np.column_stack([both[:,[0,1,2,3,4,5,6]]])
    local=np.column_stack((np.sin(both[:,0]),np.cos(both[:,0]),both[:,11:14]))
    av=a[:,:,0]
    other=x[:,roster,85]
    kin=np.column_stack([other,a[:,roster,11],a[:,roster,12]])
    mixed=np.column_stack([both[:,[3,4,5]],sub[:,:3]])
    wrong=np.column_stack((both[:,[7,8,9,0,10]],a[:,(j-1)%6,2]))
    # Two samples earlier, never wrap across a gap or a change of record.
    shifted=np.zeros_like(mixed)
    eligible=(d["continuation"]&np.r_[False,d["continuation"][:-1]])
    ix=np.flatnonzero(eligible)
    shifted[ix]=mixed[ix-2]
    return dict(pose=local,configuration=np.column_stack([np.sin(av),np.cos(av)]),other=kin,
            gravity=both[:,1:3],motor=both[:,3:6],mechanics=mixed,wrong=wrong,lag2=shifted)


def coefficients(A,Y,reg):
    x=A.T@A/len(A)
    return np.linalg.solve(x+reg*np.eye(A.shape[1]),A.T@Y/len(A))


def calibration(tr,test):
    # Project extra signals off a matched local predictor. No test target participates.
    projections=[]
    for j in range(6):
        a=descriptor(tr,j)
        b=descriptor(test,j)
        x,y,_,_=prior.standardize(tr["x"][:,88*j:88*(j+1)],test["x"][:,88*j:88*(j+1)])
        col=[a[k].shape[1]for k in PROJECTS]
        q,z,_,_=prior.standardize(np.column_stack([a[k]for k in PROJECTS]),np.column_stack([b[k]for k in PROJECTS]))
        beta=coefficients(x,q,.01)
        u0,v0,_,_=prior.standardize(q-x@beta,z-y@beta)
        blocks=np.split(u0,np.cumsum(col)[:-1],1)
        unknown=np.split(v0,np.cumsum(col)[:-1],1)
        values={}
        for name,u,v in zip(PROJECTS,blocks,unknown,strict=True):
            H=u.T@u/len(u)+.1*np.eye(u.shape[1])
            values[name]=(u,v,np.linalg.inv(H))
        projections.append(values)
    return projections


def increments(project,err,scale):
    guess=[]
    for j,vals in enumerate(project):
        y=err[:,j]
        updates=[]
        for key in PROJECTS:
            u,v,inv=vals[key]
            coeff=inv@(u.T@y)/len(u)
            updates.append(v@coeff)
        guess.append(np.stack(updates,1))
    g=np.stack(guess,2)
    return np.clip(g,-3.*scale,3.*scale)


def running(delta,base,label,scale,keep,check=False):
    # The most recent completed measurement may alter only a subsequent output.
    forget=.9
    start=np.zeros_like(delta[0])
    h=start.copy()
    g=start.copy()
    last_g=start.copy()
    last_h=start.copy()
    bias=np.zeros_like(base[0])
    output=[]
    prior=.25*scale**2
    for j in range(len(keep)):
        if not keep[j]:
            g.fill(0.)
            h.fill(0.)
            last_g.fill(0.)
            last_h.fill(0.)
            bias.fill(0.)
        z=delta[j]
        use=(g/(h+prior)).clip(0.,1.)
        stale=(last_g/(last_h+prior)).clip(0.,1.)
        record=np.stack((z,z*use,z*stale),1).reshape(-1,6,2)
        output.append(np.concatenate((bias[None],record),axis=0)+base[j])
        # No actual outcome is read until the candidate vector has been emitted.
        residual=label[j]-base[j]
        last_g,last_h=g,h
        h=forget*h+z*z
        g=forget*g+z*residual
        bias=.9*bias+.1*residual
    answer=np.stack(output)
    if check:
        cut=len(keep)//2
        v=label.copy()
        v[cut:]+=np.array([.01,.2])
        alt=running(delta,base,v,scale,keep)
        np.testing.assert_array_equal(answer[:cut+1],alt[:cut+1])
        assert not np.array_equal(answer,alt)
    return answer


@t.inference_mode()
def local(weights,x):
    # Evaluate only the six local masks. Do not assign labels from other records.
    x=t.as_tensor(x,dtype=t.float32)
    r=weights["weights"]
    values=[]
    for j in range(6):
        assert r["mask"][j].count_nonzero()==88
        w=r["w1"][j,88*j:88*(j+1)]*r["norm"][j]
        h=fun.silu(x[:,88*j:88*(j+1)]@w+r["b1"][j])
        h=fun.silu(h@r["w2"][j]+r["b2"][j])
        values.append(h@r["w3"][j]+r["b3"][j])
    a=t.stack(values,1).double()
    return (a*weights["scale"]+weights["offset"]).numpy()


def files(j):
    f=R/f"arm_fold_{j:02d}.npz"
    return [f,f.with_suffix(".json")]


def fit(j):
    t.set_num_threads(1)
    fam=FAMILIES[j]
    a,b=panel("train"),panel("validation")
    tr=subset(a,a["family"]!=fam)
    pick=np.flatnonzero((b["family"]==fam)if j else np.ones(len(b["family"]),bool))
    test=subset(b,pick)
    assert len(np.unique(tr["rec"]))==(88 if j else 96)
    assert not test["continuation"][0]
    extra=calibration(tr,test)
    snap=prior.PLACE/f"fold_{j:02d}.npz"
    meta=geo.read(prior.PLACE/"locked.json")
    assert meta["source"]==prior.signature() and meta["files"][snap.name]==sha(snap)
    old=load(snap)
    np.testing.assert_array_equal(old["index"],pick)
    train_x,test_x,center,unit=prior.standardize(tr["x"],test["x"])
    results={}
    gaps=[]
    for s in SEEDS:
        p=prior.PLACE/f"model_{j:02d}_{s}.pt"
        receipt=geo.read(p.with_suffix(".json"))
        assert receipt["version"]==prior.signature()and receipt["weight"]==sha(p)
        w=t.load(p,map_location="cpu",weights_only=True)
        np.testing.assert_allclose(center,w["mean"].numpy(),rtol=0.,atol=1.e-12)
        np.testing.assert_allclose(unit,w["units"].numpy(),rtol=0.,atol=1.e-12)
        here=local(w,train_x)
        replay=local(w,test_x)
        original=old[str(s)][:,0]
        gaps.append(float(abs(replay-original).max()))
        np.testing.assert_allclose(replay,original,rtol=1.e-4,atol=2.e-6)
        err=tr["y"]-here
        scale=err.std(0).clip(1.e-8)
        change=increments(extra,err,scale)
        following=running(change,original,test["y"],scale,test["continuation"],check=True)
        direct=np.stack([original,old[str(s)][:,3],old["ridge"][:,0]],1)
        result=np.concatenate((direct,following),1)
        assert result.shape==(len(pick),len(OPTIONS),6,2)and np.isfinite(result).all()
        results[str(s)]=result
    q,r=files(j)
    save(q,index=pick,**results)
    write(r,dict(group=fam,fold=j,old=sha(snap),sha=sha(q),source=signed(__file__,geo.__file__,prior.__file__),
                 records=len(np.unique(tr["rec"])),training=len(tr["x"]),evaluation=len(pick),gap=max(gaps)))
    print(j,fam,len(pick),gaps,flush=True)


def lock():
    entries={}
    for j in range(13):
        f,r=files(j)
        q=geo.read(r)
        assert q["sha"]==sha(f) and q["source"]==signed(__file__,geo.__file__,prior.__file__)
        entries[str(j)]=sha(r)
    write(R/"frozen.json",dict(records=entries,methods=OPTIONS,geometry=sha(R/"geometry.json")))
    print("locked",len(entries),len(OPTIONS))


if __name__=="__main__":
    if sys.argv[1]=="queue":
        from jobs39 import job,run
        work=[job(f"fold{j}",["arm_read39.py",j],files(j),sources=[SRC/"arm_data39.py"],
            inputs=[R/"geometry.json",R/"train.npz",R/"validation.npz"])for j in range(13)]
        work.append(job("lock",["arm_read39.py","lock"],[R/"frozen.json"],deps=[k for k,_ in work]))
        run("arm39",work,dict(cpu=3,gpu=1),check="--check"in sys.argv)
    elif sys.argv[1]=="lock":
        lock()
    else:
        fit(int(sys.argv[1]))
