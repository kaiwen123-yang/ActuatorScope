"""Paired free-motion targets on the old public train/validation folds. No contact force label in this module."""
from base39 import *
import tempfile
import time
import torch as t
import free_data39 as data
import free_fit39 as old
from free_data39 import AXES,INNER
from free_fit39 import STEPS,BATCH,Readout,save_torch
from jobs39 import job,run

ROOT=OUT/"paired"
for folder in ("pred","weights","report","staging"):
    (ROOT/folder).mkdir(exist_ok=True,parents=True)
R=ROOT/"report"
CHECK=R/"paired_pilot.json"
LOCK=ROOT/"frozen.json"
METHODS=("command","pose","pair_motion","pair_error","pair_past")
REF="self_error"
ALL=(*METHODS,REF)
PREVIOUS={"command":"motion50","pose":"motion50","pair_motion":"motion50",
          "pair_error":"error50","pair_past":"past50","self_error":"error50"}
SIGNED=[Path(old.__file__),Path(data.__file__),CODE/"tools/r38/latent_train38.py"]


def source():
    return {**old.source(),**signed(__file__,*SIGNED)}


def files(axis,m,s,fold):
    if m==REF:
        return data.paths(axis,"error50",s,fold)
    tag=data.prefix(axis,m,s,fold)
    return [ROOT/"pred"/(tag+".npz"),ROOT/"pred"/(tag+".json"),ROOT/"weights"/(tag+".pt")]


def counterpart(d):
    a,b=[np.flatnonzero(d["ref"]==j)for j in (0,1)]
    assert len(a)==len(b)==32781
    match=np.empty(len(a)*2,dtype=np.int64)
    match[a]=b
    match[b]=a
    np.testing.assert_array_equal(match[match],np.arange(len(match)))
    assert (d["ref"]!=d["ref"][match]).all()
    for key in ("axis","inner","row","part"):
        np.testing.assert_array_equal(d[key],d[key][match])
    uv=d["inputs"][:,:4]+d["inputs"][:,8:12]
    gap=float(abs(uv-uv[match]).max())
    assert gap<=1.e-12
    np.testing.assert_array_equal(uv.round(11),uv[match].round(11))
    return match,gap


def visible(d,m):
    x=d["inputs"]
    if m in ("command","pose"):
        target=(x[:,:4]+x[:,8:12]).round(11)
        last=np.arange(len(x))-1
        last[d["row"]==0]+=1
        assert (d["uid"][last]==d["uid"]).all()
        return np.column_stack([target,target-target[last]if m=="command"else x[:,:4]])
    return x[:,:old.SHAPE[PREVIOUS[m]][1]]


def tensors(d,fit,m):
    if m not in ("command","pose"):
        return old.tensors(d,fit,PREVIOUS[m])
    _,y,base,unit_y,_,_=old.tensors(d,fit,"motion50")
    w=data.weights(d,fit)
    x=visible(d,m)
    center=w@x[fit]
    unit=np.sqrt(w@np.square(x[fit]-center)).clip(1.e-6)
    value=t.from_numpy(np.ascontiguousarray((x-center)/unit,dtype="f"))
    return value,y,base,unit_y,center,unit


def recipe(axis,m,seed,fold):
    return dict(model=m,axis=axis,seed=seed,inner=fold,steps=STEPS,batch=BATCH,
             source=source(),inputs=sha(data.META),history=50,threads=1)


def fit_model(d,fit,test,axis,m,seed,fold,path,stop):
    t.manual_seed(seed)
    x,y,base,unit_y,center,unit=tensors(d,fit,m)
    net=Readout(x.size(1))
    optimizer=t.optim.AdamW(net.parameters(),lr=.001,weight_decay=1.e-6)
    order=old.batches(d,fit,seed,axis,fold)
    matched,_=counterpart(d)
    uses_contact=m.startswith("pair_")
    rng=np.random.default_rng([392913,ord(axis),fold,seed])
    choose=rng.random(size=order.shape)<.5 if uses_contact else np.zeros_like(order,bool)
    start=0
    trace=[]
    algorithm=recipe(axis,m,seed,fold)
    if path.exists():
        state=t.load(path,map_location="cpu",weights_only=True)
        assert state["recipe"]==algorithm and state["step"]<=stop
        start=state["step"]
        trace=state["curve"]
        net.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        t.set_rng_state(state["rng"])
        del state
    inputs=np.where(choose,matched[fit[order]],fit[order])
    assert not np.intersect1d(d["uid"][inputs],d["uid"][test]).size
    assert np.array_equal(d["ref"][inputs]==0,choose)
    assert not (d["part"][inputs]!=0).any() and (d["axis"][inputs]!=AXES.index(axis)).all()
    assert (d["uid"][inputs-49]==d["uid"][inputs]).all()
    start_time=time.monotonic()
    net.train()
    for i in range(start,stop):
        optimizer.zero_grad(set_to_none=True)
        est=net(old.inputs(x,inputs[i],PREVIOUS[m]))
        loss=(est-y[order[i]]).square().mean()
        loss.backward()
        t.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
        optimizer.step()
        trace.append(float(loss.detach()))
        if (i+1)%128==0 or i+1==stop:
            save_torch(path,dict(model=net.state_dict(),optimizer=optimizer.state_dict(),rng=t.get_rng_state(),
                step=i+1,recipe=algorithm,curve=trace,center=t.tensor(center),unit=t.tensor(unit),scale=float(unit_y)))
            print(axis,m,seed,fold,i+1,round(np.mean(trace[-128:]),6),round(time.monotonic()-start_time,2),flush=True)
    net.eval()
    values=[]
    with t.inference_mode():
        for j in range(0,len(test),256):
            use=test[j:j+256]
            assert (d["uid"][use-49]==d["uid"][use]).all()
            values.append(base[use]+unit_y*net(old.inputs(x,use,PREVIOUS[m])).numpy().astype("d"))
    return np.vstack(values),dict(steps=stop,contact=int(choose[:stop].sum()),
          count=int(order[:stop].size),schedule=digest(order),flip=digest(choose),start=np.mean(trace[:128]),
          end=np.mean(trace[-128:]),elapsed=time.monotonic()-start_time)


def one(axis,m,s,fold):
    old.fixed()
    assert m in METHODS and read(CHECK)["source"]==source()
    d=data.get()
    fit,test=data.split(d,axis,fold)
    f,r,net=files(axis,m,s,fold)
    values,stats=fit_model(d,fit,test,axis,m,s,fold,net,STEPS)
    if m=="command":
        mask=d["ref"][test]==0
        gap=abs(values[mask]-values[~mask]).max()
        assert gap<1.e-6,gap
        stats["difference"]=float(gap)
    save(f,rows=test,estimate=values)
    write(r,dict(recipe=recipe(axis,m,s,fold),training=digest(fit),observed=digest(test),
                 output=sha(f),weight=sha(net),**stats))


def pilot():
    old.fixed()
    d=data.get()
    match,gap=counterpart(d)
    assert (visible(d,"command")==visible(d,"command")[match]).all()
    train,query=data.split(d,"x",0)
    idx=query[::max(len(query)//256,1)]
    checks=[]
    with tempfile.TemporaryDirectory(dir=ROOT/"staging")as folder:
        for m in ALL:
            prefix=Path(folder)/m
            def run0(f,n):
                return fit_model(d,train,idx,"x",m,6101,0,prefix.with_suffix(f),n)
            values,stats=run0(".continuous",8)
            run0(".second",3)
            restored,extra=run0(".second",8)
            np.testing.assert_array_equal(values,restored)
            a=t.load(prefix.with_suffix(".continuous"),map_location="cpu",weights_only=True)
            b=t.load(prefix.with_suffix(".second"),map_location="cpu",weights_only=True)
            assert a["curve"]==b["curve"]and all(t.equal(v,b["model"][k])for k,v in a["model"].items())
            if m==REF:
                existing,_=old.neural(d,train,idx,"x","error50",6101,0,prefix.with_suffix(".old"),8)
                np.testing.assert_array_equal(values,existing)
                c=t.load(prefix.with_suffix(".old"),map_location="cpu",weights_only=True)
                assert a["curve"]==c["curve"]and all(t.equal(v,c["model"][k])for k,v in a["model"].items())
            checks.append(dict(variant=m,train=len(train),queries=len(idx),updates=8,reloaded=True,
                            contact=stats["contact"],old_equal=m==REF))
    write(CHECK,dict(source=source(),paired_rows=len(match)//2,max_position_gap=gap,command_decimals=11,
          checks=checks,prior=sha(old.LOCK)))
    print("paired",gap,len(checks),flush=True)


def lock():
    d=data.get()
    prior=read(old.LOCK)
    assert prior["signature"]==old.source()
    rows=[]
    signed_files={}
    for axis in AXES:
        for s in SEEDS:
            for fold in INNER:
                fit,test=data.split(d,axis,fold)
                schedules=[]
                flips=[]
                for m in ALL:
                    f,r,w=files(axis,m,s,fold)
                    q=read(r)
                    assert q["output"]==sha(f)and q["weight"]==sha(w)
                    if m==REF:
                        assert prior["subjects"][r.name]==sha(r)
                        assert q["recipe"]==old.state(axis,"error50",s,fold)
                    else:
                        assert q["recipe"]==recipe(axis,m,s,fold) and q["steps"]==STEPS
                        assert q["training"]==digest(fit)and q["observed"]==digest(test)
                    np.testing.assert_array_equal(load(f,"rows")["rows"],test)
                    hist=t.load(w,map_location="cpu",weights_only=True)
                    assert hist["step"]==STEPS and len(hist["curve"])==STEPS
                    assert all(int(v["step"])==STEPS for v in hist["optimizer"]["state"].values())
                    assert np.isfinite(hist["curve"]).all()
                    schedules.append(q["schedule"])
                    if m.startswith("pair_"):
                        flips.append(q["flip"])
                    name=data.prefix(axis,m,s,fold)
                    signed_files[name]=sha(r)
                    rows.append(dict(name=name,axis=axis,method=m,seed=s,fold=fold,steps=STEPS,refit=int(m!=REF),
                         contact=q.get("contact",0),positions=BATCH*STEPS,loss_first=np.mean(hist["curve"][:128]),
                         loss_final=np.mean(hist["curve"][-128:]),command_difference=q.get("difference","")))
                assert len(set(schedules))==1 and len(set(flips))==1
    assert len(rows)==270 and sum(a["refit"]for a in rows)==225
    export(R/"paired_models.csv",rows)
    write(LOCK,dict(source=source(),input=sha(data.META),old=sha(old.LOCK),members=signed_files,
                    reused=45,trained=225,updates=225*STEPS,models=sha(R/"paired_models.csv")))
    print(len(rows),"trained",225,flush=True)


def graph(dry=False):
    names=[]
    for fold in INNER:
        for axis in AXES:
            for seed in SEEDS:
                for m in METHODS:
                    name=data.prefix(axis,m,seed,fold)
                    names.append(name)
                    yield job(name,["paired_fit39.py","fit",axis,m,seed,fold],files(axis,m,seed,fold),
                       sources=SIGNED,inputs=[]if dry else [CHECK,data.META])
    yield job("lock",["paired_fit39.py","lock"],[LOCK,R/"paired_models.csv"],deps=names,
             sources=SIGNED,inputs=[]if dry else [CHECK,old.LOCK])


if __name__=="__main__":
    cmd=sys.argv[1]
    if cmd=="pilot":
        pilot()
        assert len(dict(graph(True)))==226
    elif cmd=="queue":
        run("pairedfit",graph(),dict(cpu=8,gpu=1),check="--check"in sys.argv)
    elif cmd=="lock":
        lock()
    else:
        assert cmd=="fit"
        one(sys.argv[2],sys.argv[3],int(sys.argv[4]),int(sys.argv[5]))
