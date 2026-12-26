"""Length-matched continuations. Equal initial weights, orders and counts, different label horizon."""
from pathlib import Path
import math
import sys,time
import numpy as np
import torch as t
from core38 import D,SRC,DOC,SEEDS,SPEC,read,write,sha,signed,load
from horizon_data38 import T,N,LEARN,VALID,STUDY,STAGES
import latent_train38 as old
import latent_observer38 as ob

EPOCHS=16
BATCH=512
FIELDS=("overall","previous","added","early_q_mrad","late_q_mrad","early_shaft_Nm","late_shaft_Nm",
        "original_q_mrad","original_shaft_Nm","moment_Nm","accuracy")


class ReadOnce:
    def __init__(self,net):
        self.net=net
        self.method=net.method
        self.units=net.units
        self.step_scale=net.step_scale
        self.read=net.read

    def given(self,p,z,h,prev,y,action):
        self.args=(p,z,h,prev,y)
        return self.net.given(*self.args,action)


def source():
    return dict(**old.sources(),**signed(__file__,SRC/"horizon_data38.py"))


def data(tag,limit=None):
    assert tag in (*LEARN,VALID[0])
    pair=old.batch(tag,limit)
    f=T/"teacher"/(tag+".npz")
    assert sha(f)==read(T/"results/verified.json")["files"][tag]
    more=load(f)
    return (*pair,*(t.from_numpy(more[k][:limit]).cuda()for k in ("action","truth")))


def staging():
    result={}
    for length in old.LENGTHS:
        blocks=[k for k in LEARN if SPEC[k][2]==length]
        count=sum(SPEC[k][1]for k in blocks)*2
        arrays=None
        j=0
        for k in blocks:
            x=data(k)
            if arrays is None:
                arrays=tuple(z.new_empty((count,*z.shape[1:]))for z in x)
            for dest,src in zip(arrays,x,strict=True):
                dest[j:j+len(src)].copy_(src)
            j+=len(x[0])
        assert j==count and j%BATCH==0
        result[length]=arrays
        print("staged",length,j,flush=True)
    return result


def loss(net,x,length):
    observed=ReadOnce(net)
    original,stats=old.loss(observed,x[:7],1.)
    w,worlds=net.given(*observed.args,x[7])
    y=(worlds*w[:,None,:,None,None]).sum(2)
    assert y.shape==x[8].shape and y.shape[1:]==(3,50,6)
    d=y-x[8]
    err=d[:,:,:length]/net.step_scale
    effect=err[:,1:]-err[:,:1]
    did=effect[1::2]-effect[::2]
    penalty=old.norm(err).mean()+.65*old.norm(effect).mean()
    if net.method!="nodiff":
        penalty=penalty+.38*old.norm(did).mean()
    total=original+penalty
    with t.no_grad():
        q=lambda v:v.square().mean((1,2)).sqrt().mean()
        values=t.stack([total,original,penalty,1000.*q(d[:,:,:10,3]),1000.*q(d[:,:,10:,3]),
                   q(d[:,:,:10,4]),q(d[:,:,10:,4]),*stats[-4:]])
    return total,values


def seed_model(method,seed):
    old.setup(seed)
    return ob.fetch(method,seed).train()


def pilot(method):
    net=seed_model(method,6101)
    values=[]
    for length in old.LENGTHS:
        k=next(k for k in LEARN if SPEC[k][2]==length)
        x=data(k,128)
        q=x[-1].clone()
        q[:,:,10:,3:5]+=.03
        def gradient(d,span):
            net.zero_grad(set_to_none=True)
            value,row=loss(net,d,span)
            value.backward()
            g=t.cat([v.grad.flatten() for v in net.parameters()if v.grad is not None])
            assert t.isfinite(g).all() and t.isfinite(row).all()
            return value.item(),g
        a,g=gradient(x,10)
        b,h=gradient((*x[:-1],q),10)
        c,r=gradient(x,50)
        s,v=gradient((*x[:-1],q),50)
        rel=float((h-g).norm()/g.norm())
        diff=float((v-r).norm()/r.norm())
        assert a==b and rel<1.e-6 and c!=s and diff>1.e-4
        result=dict(block=k,histories=len(q),history=length,short=a,long=c,
                    short_gradient_gap=rel,long_gradient_change=diff)
        print(result,flush=True)
        values.append(result)
    write(T/"results"/("pilot_"+method+".json"),dict(method=method,source=source(),tests=values))


@t.no_grad()
def validation(net,x,length):
    net.eval()
    records=[loss(net,z,length)[1]for z in zip(*(v.split(BATCH)for v in x),strict=True)]
    value=t.stack(records).mean(0)
    assert t.isfinite(value).all()
    net.train()
    return value.tolist()


def stem(method,stage,seed):
    return T/"models"/f"{method}_{stage}_{seed}.pt"


def fetch(method,stage,seed):
    assert method in STUDY and stage in STAGES and seed in SEEDS
    f=stem(method,stage,seed)
    a=read(f.with_suffix(".json"))
    assert a["sha"]==sha(f) and a["recipe"]["source"]==source()
    net=ob.Observer(method)
    net.load_state_dict(t.load(f,map_location="cpu",weights_only=True))
    return net.cuda().eval()


def train(method,stage,seed):
    assert method in STUDY and stage in STAGES and seed in SEEDS
    f=stem(method,stage,seed)
    checkpoint=f.with_suffix(".resume")
    info=f.with_suffix(".json")
    initial=N/"models"/f"{method}_{seed}.pt"
    length=10 if stage=="short" else 50
    pilot=read(T/"results"/("pilot_"+method+".json"))
    assert pilot["source"]==source()
    recipe=dict(method=method,stage=stage,seed=seed,initial=sha(initial),horizon=length,batch=BATCH,
        epochs=EPOCHS,source=source(),data=sha(T/"results/verified.json"))
    if info.exists():
        assert read(info)["recipe"]==recipe and read(info)["sha"]==sha(f)
        return
    net=seed_model(method,seed)
    opt=t.optim.AdamW(net.parameters(),lr=.00035,weight_decay=.006,fused=True)
    curve=[]
    if checkpoint.exists():
        carry=t.load(checkpoint,map_location="cpu",weights_only=True)
        assert carry["recipe"]==recipe
        opt.load_state_dict(carry["optimizer"])
        net.load_state_dict(carry["model"])
        curve=carry["curve"]
        del carry
    val=data(VALID[0])
    x=staging()
    start=time.perf_counter()
    first=curve[-1]["seconds"]if curve else 0.
    for e in range(len(curve),EPOCHS):
        trace=[]
        for j,(L,rows) in enumerate(old.schedule(seed,e+40)):
            step=e*256+j
            lr=(.05+.475*(1+math.cos(math.pi*step/(256*EPOCHS))))*min(1.,(step+1)/120.)
            opt.param_groups[0]["lr"]=.00035*lr
            inputs=tuple(a.index_select(0,rows)for a in x[L])
            opt.zero_grad(set_to_none=True)
            value,terms=loss(net,inputs,length)
            value.backward()
            grad=t.nn.utils.clip_grad_norm_(net.parameters(),3.,foreach=True)
            opt.step()
            trace.append(t.cat([terms,grad[None]]))
        out=t.stack(trace)
        assert t.isfinite(out).all() and out.shape==(256,len(FIELDS)+1) and out[:,-1].min()>0.
        metrics=validation(net,val,length)
        curve.append(dict(epoch=e+1,train=out.mean(0).tolist(),valid=metrics,
                 seconds=first+time.perf_counter()-start))
        old.save_torch(checkpoint,dict(model=net.state_dict(),optimizer=opt.state_dict(),curve=curve,recipe=recipe))
        print(method,stage,seed,e+1,np.round(metrics[3:9],5).tolist(),round(curve[-1]["seconds"],1),
              t.cuda.max_memory_allocated()//2**20,flush=True)
    assert source()==recipe["source"]
    old.save_torch(f,net.state_dict())
    write(info,dict(recipe=recipe,curve=curve,fields=FIELDS,sha=sha(f),resume=sha(checkpoint),
               steps=EPOCHS*256,peak_mib=t.cuda.max_memory_allocated()//2**20))
    fetch(method,stage,seed)


def graph():
    from queue38 import add,test
    items={}
    code=[Path(k).name for k in source() if Path(k).parent.name=="r38"]
    for method in STUDY:
        add(items,"durcheck_"+method,["horizon_train38.py","pilot",method],
           ["duration/results/pilot_"+method+".json"],["dursplit","nmodel_"+method+"_6101"],
            gpu=5400,ram=4100,sources=code)
        for seed in SEEDS:
            for stage in STAGES:
                k=f"{method}_{stage}_{seed}"
                add(items,"durfit_"+k,["horizon_train38.py","train",method,stage,str(seed)],
                    ["duration/models/"+k+"."+s for s in ("pt","json","resume")],
                    ["durcheck_"+method,f"nmodel_{method}_{seed}"],gpu=16100,ram=4400,disk=130,sources=code)
    print(len(items),test(items))
    write(DOC/"horizon_train.json",items)


if __name__=="__main__":
    if sys.argv[1]=="graph":
        graph()
    elif sys.argv[1]=="pilot":
        pilot(sys.argv[2])
    else:
        assert sys.argv[1]=="train"
        train(sys.argv[2],sys.argv[3],int(sys.argv[4]))
