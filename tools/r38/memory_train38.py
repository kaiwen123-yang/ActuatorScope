"""Train the six predeclared M variants once on the U trajectories with matched paired updates."""
import math
import sys
import time
import numpy as np
import torch as t
from core38 import SEEDS,SRC,DOC,D,SPEC,read,write,signed,sha
import program_train38 as driver
from program_train38 import BATCH,STEPS,TRAIN,LENGTHS,PILOT,VALID,FIELDS,order,save_torch
from program_data38 import data,U
from memory_physics38 import M,S
import memory_interface38 as checks
import memory_observer38 as net
from memory_observer38 import METHODS

EPOCHS=12
PEAK=(.0002,.00085)
FIT=tuple((m,s)for m in METHODS for s in SEEDS)


def source():
    return {**driver.source(),**checks.signature(),**signed(__file__,SRC/"memory_check38.py")}


def model_file(m,seed):
    return M/"models"/f"{m}_{seed}.pt"


def recipe(m,seed):
    b=net.weight(m)
    u=U/"models"/f"{b}_{seed}.pt"
    meta=read(u.with_suffix(".json"))
    parent=read(D/"state"/f"up_fit_{b}_{seed}.json")
    assert parent["status"]=="ok" and parent["out"][str(u.relative_to(D))]==sha(u)==meta["weights"]
    assert meta["recipe"]["version"]==driver.source() and meta["steps"]==8192
    return dict(method=m,seed=seed,mechanics=net.version(),version=source(),input=sha(driver.S/"split.json"),
           initial=sha(u),initial_model=b,initial_steps=8192,epochs=EPOCHS,peak=list(PEAK),batch=BATCH,
           steps=STEPS,clip=3.,warm=256)


def one(tag,limit=None):
    values=driver.one(tag,limit)
    v=data(tag)
    u=t.from_numpy(np.ascontiguousarray(v["cmd"][:limit],"f")).cuda()
    t.testing.assert_close(u[:,-1],values[2],atol=0.,rtol=0.)
    return (*values,u)


def unpack(values):
    return ((values[0],values[-1]),*values[1:-1])


def datasets():
    results={}
    for length in LENGTHS:
        tags=[k for k in TRAIN if SPEC[k][2]==length]
        n=sum(SPEC[k][1]for k in tags)*4
        arrays=None
        at=0
        for tag in tags:
            values=one(tag)
            if arrays is None:
                arrays=[x.new_empty((n,*x.shape[1:]))for x in values]
            for v,w in zip(values,arrays,strict=True):
                w[at:at+len(v)].copy_(v)
            at+=len(values[0])
        assert at==n and n%BATCH==0
        results[length]=arrays
        print("loaded",length,n,flush=True)
    return results


def optimizer(model):
    main,new=[],[]
    for k,v in model.named_parameters():
        (new if k.startswith(("embed.","gate."))else main).append(v)
    groups=[dict(params=main,lr=PEAK[0])]
    if new:
        groups.append(dict(params=new,lr=PEAK[1]))
    return t.optim.AdamW(groups,weight_decay=.006,fused=True)


def step(model,opt,values,num):
    rate=(.05+.475*(1.+math.cos(math.pi*num/(STEPS*EPOCHS))))*min(1.,(num+1.)/256.)
    for j,g in enumerate(opt.param_groups):
        g["lr"]=PEAK[j]*rate
    opt.zero_grad(set_to_none=True)
    loss,record=driver.objective(model,unpack(values),1.)
    loss.backward()
    norm=t.nn.utils.clip_grad_norm_(model.parameters(),3.,foreach=True)
    opt.step()
    return t.cat([record,norm[None]])


def loader(method,seed):
    driver.setup(seed)
    return net.init(method,seed)


def pilot(method):
    assert read(S/"interface.json")["source"]==checks.signature()
    seed=6101
    spec=recipe(method,seed)
    model=loader(method,seed)
    opt=optimizer(model)
    rows=[]
    # The continuation is checked by restoring both model and Adam state, then repeating step 3.
    from io import BytesIO
    trial=one(PILOT,128)
    tick=time.monotonic()
    for k,tag in enumerate((PILOT,TRAIN[13],PILOT,TRAIN[2])):
        batch=trial if tag==PILOT else one(tag,512)
        if k==2:
            checkpoint=BytesIO()
            t.save([model.state_dict(),opt.state_dict()],checkpoint)
        result=step(model,opt,batch,k)
        assert result.isfinite().all()and result[-1]>0
        if method in net.REVISE:
            norms=[float(v.grad.norm())for name,v in model.named_parameters()if name.startswith("gate.")]
            assert len(norms)>=6 and min(norms)>0
        row=dict(ticks=batch[0].shape[1],histories=len(batch[0]),step=k+1,loss=float(result[0]),
                 grad=float(result[-1]),peak=t.cuda.max_memory_allocated()//2**20)
        rows.append(row)
        if k==2:
            checkpoint.seek(0)
            saved,carry=t.load(checkpoint,map_location="cpu",weights_only=True)
            other=loader(method,seed)
            opt2=optimizer(other)
            other.load_state_dict(saved)
            opt2.load_state_dict(carry)
            replay=step(other,opt2,batch,k)
            dist=max(float(abs(p-q).max().detach())for p,q in zip(model.parameters(),other.parameters(),strict=True))
            assert dist<2.e-6
            t.testing.assert_close(result,replay,atol=1.e-5,rtol=1.e-5)
            del other,opt2
        print(method,row,round(time.monotonic()-tick,2),flush=True)
    write(S/f"pilot_{method}.json",dict(recipe=spec,rows=rows,resume_max=dist))


@t.inference_mode()
def monitor(model,x):
    model.eval()
    y=t.stack([driver.objective(model,unpack(b),1.)[1]for b in zip(*(v.split(256)for v in x),strict=True)])
    assert t.isfinite(y).all()
    model.train()
    return y.mean(0).tolist()


def learn(method,seed):
    assert (method,seed)in FIT
    assert read(S/f"pilot_{method}.json")["recipe"]==recipe(method,6101)
    f=model_file(method,seed)
    stamp=f.with_suffix(".json")
    checkpoint=f.with_suffix(".resume")
    spec=recipe(method,seed)
    if stamp.exists():
        r=read(stamp)
        assert r["model"]==sha(f) and r["resume"]==sha(checkpoint)and r["recipe"]==spec
        return
    model=loader(method,seed)
    opt=optimizer(model)
    curve=[]
    if checkpoint.exists():
        r=t.load(checkpoint,map_location="cpu",weights_only=True)
        assert spec==r["recipe"]
        model.load_state_dict(r["model"])
        opt.load_state_dict(r["opt"])
        curve=r["curve"]
        print("resumed",len(curve),flush=True)
        del r
    val=one(VALID)
    db=datasets()
    tic=time.monotonic()
    start=curve[-1]["elapsed"]if curve else 0.
    for epoch in range(len(curve),EPOCHS):
        rows=[]
        for i,(length,indices)in enumerate(order(seed,epoch+32)):
            current=tuple(a.index_select(0,indices)for a in db[length])
            rows.append(step(model,opt,current,epoch*STEPS+i))
            if (i+1)%64==0:
                assert t.stack(rows[-64:]).isfinite().all()
                print("batch",epoch+1,i+1,round(time.monotonic()-tic,1),flush=True)
        a=t.stack(rows)
        assert a.shape==(STEPS,len(FIELDS)+1) and a.isfinite().all() and a[:,-1].min()>0
        valid=monitor(model,val)
        curve.append(dict(epoch=epoch+1,train=a.mean(0).tolist(),valid=valid,elapsed=start+time.monotonic()-tic))
        save_torch(checkpoint,dict(recipe=spec,curve=curve,model=model.state_dict(),opt=opt.state_dict()))
        print(method,seed,epoch+1,np.round(valid[6:12],6).tolist(),round(curve[-1]["elapsed"],2),
              t.cuda.max_memory_allocated()//2**20,flush=True)
    assert spec==recipe(method,seed)
    save_torch(f,model.state_dict())
    write(stamp,dict(recipe=spec,steps=EPOCHS*STEPS,model=sha(f),resume=sha(checkpoint),curve=curve,fields=FIELDS,
         peak_mib=t.cuda.max_memory_allocated()//2**20,parameters=sum(p.numel()for p in model.parameters())))
    net.fetch(method,seed)


if __name__=="__main__":
    if sys.argv[1]=="pilot":
        pilot(sys.argv[2])
    else:
        learn(sys.argv[1],int(sys.argv[2]))
