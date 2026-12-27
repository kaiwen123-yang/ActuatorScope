"""Lock unit-normalized forecasts, scale estimates and every absolute-cap decision before execution."""
from base39 import *
import torch as t
import scale_data39 as d
import scale_input39 as pre
import alias_labels39 as menu
import forecast39 as fc
import joint39 as core
from scale_data39 import G,SPEC,SCALES,PILOT,TEST,u
from latent_predict38 import tensor,setup
import laws37 as laws

METHODS=("joint","neural","direct","single","nodiff","separate")
CASES=("low","middle","high","true","hold20","hold100","hold400","osc20","osc100","osc400")
CAPS=np.array([.5,1.,2.])
EPS=1.e-7
LOCK=G/"pred/locked.json"


def signature():
    return {**d.source(),**fc.source(),**signed(__file__,pre.__file__,menu.__file__)}


def paths(tag,m):
    f=G/"pred"/(tag+"_"+m+".npz")
    return [f,f.with_suffix(".json")]


def scales(tag):
    current=d.read_anchor(tag)
    recovered=d.estimate(current["reading"])
    np.testing.assert_array_equal(recovered,current["estimate"])
    result=recovered[...,0].reshape(-1,3,6)
    base=np.ones(result.shape[:2])
    fixed=np.stack((base,1.5*base,2.*base,np.broadcast_to(SCALES,base.shape)),2)
    return np.concatenate((fixed,result),2)


def choose(price,unit):
    # Nominal relative constraints in physical units, then an extra absolute peak constraint.
    assert price.shape[1:]==(3,17,9) and unit.shape[1:]==(3,len(CASES))
    e=price.astype("d")
    delta=e-e[:,:,:1]
    gain=-delta[...,0]
    ic=delta[...,[1,2,5,6]].max(-1)
    shaft=delta[...,[3,4,7,8]].max(-1)
    check=(ic<=EPS)&(gain>.01)
    legal=check[:,:,None]&(shaft[:,:,None]*unit[...,None]<=EPS)
    peak=e[:,:,None,:,7]*unit[...,None]
    eligible=legal[:,:,:,None]&(peak[:,:,:,None]<=CAPS[None,None,None,:,None])
    rank=np.where(eligible,gain[:,:,None,None],0.)
    assert not eligible[...,0].any() and not eligible[...,1].any()
    picked=rank.argmax(-1)
    feasible=peak[...,0,None]<=CAPS[None,None,None,:]
    return dict(choice=picked.astype('i'),count=eligible.sum(-1).astype('i'),predicted_ok=(picked!=0)|feasible)


def step(m,net,x):
    assert set(x)=={"cmd","packet","ref","fit_normalized","fit_residual","fit_param","fit_score"}
    v,last,y=fc.initial(m,net,x)
    p,z,h=v
    center=(p[...,None]*z).sum(1)
    goals=tensor(x["ref"])
    actions=tensor(menu.menu())[None].expand(len(y),-1,-1).contiguous()
    coeff=laws.config((laws.CONTINUE,)*17,y.device)
    predicted=net.roll(v,last,y,goals,actions,coeff)[:,:,0]
    assert predicted.shape==(len(y),17,20,11)
    assert t.equal(predicted[:,0],predicted[:,1])and t.equal(predicted[:,:1,0].expand(-1,17,-1),predicted[:,:,0])
    return dict(motion=predicted[...,4:7],price=core.metrics(predicted,goals),state=center[:,[2,3,4,23]])


@t.inference_mode()
def predict(tag,m):
    a,prior=d.get(tag),d.prior(tag)
    n=len(a["cmd"])
    # Independent initializations assigned before any test outcomes. Identical histories share one inference.
    assignment=u.assign(tag)[1::2] if tag!=PILOT else np.full(n,6101)
    fields={**prior,"packet":a["packet"],"cmd":np.repeat(a["cmd"][:,None],3,axis=1),
            "ref":np.repeat(a["ref"][:,None],3,axis=1)}
    flat={k:arr.reshape(n*3,*arr.shape[2:])for k,arr in fields.items()}
    same=(fields["packet"][:,0]==fields["packet"][:,1]).all((1,2))
    assert same.all()
    out={}
    log={}
    for seed in np.unique(assignment):
        seed=int(seed)
        net=core.fetch(m,seed)
        f,_,r=core.files(m,seed)
        assert read(OUT/"state"/f"learning_{m}_{seed}.json")["files"][str(f.relative_to(OUT))]==sha(f)
        log[seed]=sha(r)
        index=np.flatnonzero(np.repeat(assignment==seed,3))
        key=np.column_stack([a[index].reshape(len(index),-1)for a in flat.values()])
        _,ix,undo=np.unique(key,axis=0,return_index=True,return_inverse=True)
        base=index[ix]
        y=[]
        for start in range(0,len(base),192):
            v={k:x[base[start:start+192]]for k,x in flat.items()}
            pack=step(m,net,v)
            y.append({k:x.cpu().numpy()for k,x in pack.items()})
        computed={k:np.concatenate([x[k] for x in y])for k in y[0]}
        if tag==PILOT:
            check=step(m,net,{k:x[base[::-1]]for k,x in flat.items()})
            for k,x in check.items():
                np.testing.assert_array_equal(x.cpu().numpy()[::-1],computed[k])
        for k,x in computed.items():
            if k not in out:
                out[k]=np.empty((n*3,*x.shape[1:]),x.dtype)
            out[k][index]=x[undo.ravel()]
    out={k:x.reshape(n,3,*x.shape[1:])for k,x in out.items()}
    for x in out.values():
        np.testing.assert_array_equal(x[:,0],x[:,1])
    unit=scales(tag)
    out.update(unit=unit,**choose(out["price"],unit))
    np.testing.assert_array_equal(out["choice"][:,0,:3],out["choice"][:,1,:3])
    f,r=paths(tag,m)
    save(f,**out)
    write(r,dict(model=m,weights=log,stamp=sha(f),inputs=sha(d.inputs(tag)[0]),anchors=sha(d.anchors(tag)[0]),
            calibration=sha(d.calibrated(tag)[0]),source=signature(),rows=n,
            split=None if tag==PILOT else sha(pre.SPLIT),fit=None if tag==PILOT else sha(core.MODELS/"locked.json")))
    print(tag,m,len(assignment),flush=True)


def lock():
    signed_jobs={}
    for tag in TEST:
        for m in METHODS:
            f,r=paths(tag,m)
            q=read(r)
            assert q["stamp"]==sha(f) and q["source"]==signature()
            assert q["fit"]==sha(core.MODELS/"locked.json") and q["split"]==sha(pre.SPLIT)
            assert q["inputs"]==sha(d.inputs(tag)[0]) and q["anchors"]==sha(d.anchors(tag)[0])
            assert q["calibration"]==sha(d.calibrated(tag)[0])
            assert q["weights"]=={str(s):sha(core.files(m,s)[2]) for s in SEEDS}
            signed_jobs[r.name]=sha(r)
    assert len(signed_jobs)==48
    write(LOCK,dict(choices=signed_jobs,scope="simulation_development",methods=METHODS,
           scales=SCALES.tolist(),caps=CAPS.tolist(),cases=CASES,source=signature()))
    print("locked",len(signed_jobs),flush=True)


def fetch(tag,m):
    f,r=paths(tag,m)
    if tag!=PILOT:
        assert read(LOCK)["choices"][r.name]==sha(r)
    q=read(r)
    assert q["stamp"]==sha(f)and q["source"]==signature()
    return load(f)


if __name__=="__main__":
    if sys.argv[1]=="lock":
        lock()
    elif sys.argv[1]=="pilot":
        setup()
        for m in METHODS:
            predict(PILOT,m)
    else:
        setup()
        assert read(pre.SPLIT)["groups"][sys.argv[1]]["contacts"]==sha(d.inputs(sys.argv[1])[-1])
        predict(sys.argv[1],sys.argv[2])
