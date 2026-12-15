"""Pre-score controls for equal-command-effort probes and the final observation metric."""
import argparse
from hashlib import sha256
import numpy as np
import score_orth as scoring

BASE=scoring.DATA
MODELS=("active","fixed","random","info","weighted","weighted_active")
SEEDS=(5101,5102,5103)


def freeze():
    import jax
    import jax.numpy as j
    from flax import serialization
    import orth_train as tr
    import mm_train as mm
    import joint_id as ji
    from orth_freeze import inputs,calibration,batches

    dest=BASE/"extra"
    dest.mkdir(exist_ok=True)
    h,p,ref=inputs()
    prep=mm.prepare(h)
    Q=tr.projectors(prep)[:,2]
    init,run=tr.network("query")
    template=init(jax.random.key(0),h[:1])
    head=mm.AdaptiveHead()
    _,encode=ji.encoder("query")

    @jax.jit
    def weights(w,h,c,*prep):
        z,r,_,_,uniq,total=prep
        target,d=c[:,:3],c[:,3:]
        D=j.pad(d,((0,0),(8,4)))
        L=j.log1p(j.expm1(uniq)+D)
        I=j.log1p(j.expm1(total)+D)
        z=z.at[:,8:11].add((target-z[:,8:11])*d/(1.+d))
        out=head.apply(w[1],encode(w[0],h),z,r,1.-j.exp(-L),L,I,j.asarray(0))
        return (j.repeat(j.exp(1.25*j.tanh(out[:,15:27])).reshape(len(h),6,1,2),8,axis=2).reshape(len(h),96),)

    forward=jax.jit(run)
    z=np.load(BASE/"equal_selected.npz")
    log=[]
    for seed in SEEDS:
        blob=(tr.WEIGHTS/f"both_{seed}.msgpack").read_bytes()
        with np.load(tr.WEIGHTS/f"both_{seed}.npz") as ck:
            assert str(ck["sha"])==sha256(blob).hexdigest()
        w=serialization.from_bytes(template,blob)
        for name in MODELS:
            if name.startswith("weighted"):
                cal,ids=calibration("active" if name.endswith("active") else None)
                a,=batches(lambda *x:weights(w,*x),h,cal,*prep)
                A=prep[2].astype(float)*np.sqrt(a.astype(float))[:,:,None]/(1.+(prep[1].astype(float)[:,:,None]/3.)**2)**.25
                q,C=tr.residual_projector(A,[8,9,10])
                q=q.astype("f")
                relative=lambda P:np.linalg.norm(C@P,axis=(1,2))/(1e-10+np.linalg.norm(C,axis=(1,2)))
                before,after=relative(Q),relative(q)
                assert after.max()<1e-5
                log.append(dict(model=name,seed=seed,histories=len(h),median_before=np.median(before),
                                maximum_before=before.max(),median_after=np.median(after),maximum_after=after.max()))
            else:
                cal=np.repeat(z[name].reshape(-1,6),4,axis=0)
                ids=np.repeat(z[name+"_ids"],4,axis=1)
                q=Q
            def calc(h,p,c,*features):
                y,state,_,_,_=forward(w,h,features,p,None,c)
                return y,state
            y,est=batches(calc,h,p,cal,*prep,q)
            y=y.reshape(2,1536,9,200)
            choice=scoring.rms(y.astype(float)-ref[None,:,None]).argmin(-1)
            file=dest/f"{name}_{seed}.npz"
            arrays=dict(qhat=y,choice=choice,estimate=est.reshape(2,1536,8))
            if ids is not None:
                arrays["probe"]=ids
            if not file.exists():
                np.savez(file,**arrays)
            else:
                with np.load(file) as old:
                    for k,v in arrays.items():
                        np.testing.assert_array_equal(v,old[k])
            print(name,seed,flush=True)
    tr.ck.write_rows("orth_reprojection.csv",log)


def check(expected):
    rows,names,index,reference,stop=scoring.inputs()
    folders={m:BASE/"extra" for m in MODELS}
    folders.update(passive=BASE/"pred",primary=BASE/"active")
    keys,lookup={},{}
    frozen=[]
    for name,folder in folders.items():
        m=name if folder.name=="extra" else "both"
        for seed in SEEDS:
            rec,_,_=scoring.scan(folder,m,seed,reference,stop)
            if folder.name=="extra" and name!="weighted":
                archive="selected_probes.npz" if name=="weighted_active" else "equal_selected.npz"
                selector="active" if name=="weighted_active" else name
                with np.load(BASE/archive) as bank,np.load(folder/f"{m}_{seed}.npz") as run:
                    ids=run["probe"]
                    np.testing.assert_array_equal(ids,bank[selector+"_ids"].repeat(4,axis=1))
                    rec["probe_sha256"]=scoring.digest(ids,"<i8")
            keys[name,seed]=rec
            lookup[name,seed]=(folder,m)
            frozen.append(f"{name},{seed},"+",".join(str(v) for v in rec.values()))
    signature=sha256("\n".join(frozen).encode()).hexdigest()
    print("Extra SHA-256",signature,flush=True)
    if not expected:
        return
    if signature!=expected:
        raise ValueError("changed predictions")
    truth=scoring.labels(rows,stop)
    weights=scoring.bootstrap()
    res={}
    summaries=[]
    for name in folders:
        data={}
        for seed in SEEDS:
            folder,m=lookup[name,seed]
            rec,values,_=scoring.scan(folder,m,seed,reference,stop,truth)
            assert all(rec[k]==v for k,v in keys[name,seed].items() if k!="probe_sha256")
            data[seed]=values
        for v in scoring.VIEWS:
            res[name,v]=scoring.aggregate(None,v,name,names,index,data,weights)
            summaries.extend(row for row,_ in res[name,v].values())
    pairs=[("active",m) for m in ("fixed","random","info","passive")]+[
            ("weighted","passive"),("weighted_active","primary"),("fixed","info")]
    comparisons=list(scoring.compare(res,res,pairs,weights))
    scoring.write_tables("probe_extra",{"":summaries,"_comparisons":comparisons},weights)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--freeze",action="store_true")
    parser.add_argument("--expect")
    args=parser.parse_args()
    if args.freeze:
        freeze()
    check(args.expect)
