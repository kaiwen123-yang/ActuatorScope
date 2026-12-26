"""Full paired epochs. New latent training cannot read the forecast or control folds."""
from pathlib import Path
import math
import time
import os
import sys
import numpy as np
import torch as t
from torch.nn import functional as F
from core38 import D,SRC,DOC,SEEDS,SPEC,checked,read,load,write,sha,signed,raw,physical
from latent_data38 import N,LEARN,VALID
import latent_mechanics38 as dyn
import latent_observer38 as ob

BATCH=512
EPOCHS=40
LENGTHS=(157,160,224)
LABELS=("loss","class_ce","state","external","trajectory","action","interaction","decision",
        "angle_mrad","shaft_Nm","moment_Nm","accuracy")
INPUTS=("context","coast","rx","evidence")


def setup(seed):
    t.set_num_threads(1)
    t.manual_seed(seed)
    t.cuda.set_per_process_memory_fraction(.19)
    t.backends.cuda.matmul.allow_tf32=True
    t.backends.cudnn.allow_tf32=True


def save_torch(f,value):
    p=f.with_suffix(".part"+str(os.getpid()))
    t.save(value,p)
    p.replace(f)


def sources():
    return signed(__file__,ob.__file__,dyn.__file__,SRC/"latent38.cu",SRC/"core38.py",
                  SRC/"latent_data38.py",SRC/"latent_teacher38.py")


def batch(tag,limit=None):
    assert tag in (*LEARN,VALID[0],"pilot","pilot_shift")
    v=checked(tag,fields=("cmd","packet","plans"))
    ref=checked(tag,"physics",INPUTS)
    target=checked(tag,"teacher",("truth",))["truth"]
    f=N/"blocks"/(tag+".npz")
    meta=read(N/"results/targets.json")["blocks"][tag]
    assert sha(f)==meta["sha"] and sha(raw(tag,"teacher"))==meta["version"]
    labels=load(f)
    np.testing.assert_array_equal(labels["ticks"],np.arange(SPEC[tag][2]-1,47,-4)[::-1])
    features=ob.signals(v["cmd"],v["packet"],ref)
    pieces=(features,v["packet"][:,48:].astype("f"),v["cmd"][:,-1].astype("f"),
        v["plans"].astype("f"),labels["target"],labels["classes"],target)
    n=len(target)
    assert n==SPEC[tag][1]*2
    return tuple(t.from_numpy(np.ascontiguousarray(x[:limit])).cuda() for x in pieces)


def staging():
    # Each history is kept on device once per process. No persistent copy of engineered features.
    all_data={}
    for L in LENGTHS:
        keys=[k for k in LEARN if SPEC[k][2]==L]
        n=sum(SPEC[k][1]*2 for k in keys)
        slots=None
        start=0
        for tag in keys:
            data=batch(tag)
            if slots is None:
                slots=tuple(a.new_empty((n,*a.shape[1:])) for a in data)
            for dest,x in zip(slots,data,strict=True):
                dest[start:start+len(x)].copy_(x)
            start+=len(data[0])
        assert start==n and n%BATCH==0
        all_data[L]=slots
        print("on device",L,n,flush=True)
    return all_data


def schedule(seed,epoch):
    rng=np.random.default_rng([3802754,seed,epoch])
    order=[]
    for L in LENGTHS:
        n=sum(SPEC[k][1] for k in LEARN if SPEC[k][2]==L)
        rows=rng.permutation(n).reshape(-1,BATCH//2)
        matrix=(rows[:,:,None]*2+np.arange(2)).reshape(-1,BATCH)
        assert np.array_equal(np.sort(matrix.reshape(-1)),np.arange(2*n))
        indices=t.from_numpy(matrix).cuda()
        order.extend((L,row) for row in indices.unbind(0))
    rng.shuffle(order)
    assert len(order)==256
    return order


def norm(x):
    return (x.square()+1.).sqrt()-1.


def loss(net,data,weight):
    x,packet,prev,actions,truth,categories,future=data
    logits,worlds,h,_=net.read(x,packet,skip=4)
    classes=categories.long()
    prob=logits.softmax(-1)
    n=prob.size(0)
    mode=classes[...,None,None].expand(-1,-1,1,24)
    assigned=worlds.gather(2,mode).squeeze(2)
    avg=lambda a:.35*a.mean()+.65*a[:,-1].mean()
    ce=avg(-logits.log_softmax(-1).gather(-1,classes[...,None]).squeeze(-1))
    state=avg(norm((assigned-truth)/net.units).mean(-1))
    external=(prob*worlds[...,23]).sum(-1)
    diff=external-truth[...,23]
    moment=avg((diff/.040).square())
    portion=ce+4.*state+.45*moment
    p,latent,representation=prob[:,-1],worlds[:,-1],h[:,-1]
    if net.method=="history":
        with t.no_grad():
            w,all_y=net.given(p.detach(),latent.detach(),representation.detach(),prev,packet[:,-1],actions)
    else:
        w,all_y=net.given(p,latent,representation,prev,packet[:,-1],actions)
    mean=(all_y*w[:,None,:,None,None]).sum(2)
    scale=net.step_scale
    err=(mean-future)/scale
    effect=err[:,1:]-err[:,:1]
    did=effect[1::2]-effect[0::2]
    base=norm(err).mean()
    change=norm(effect).mean()
    paired=norm(did).mean()
    def cost(y):
        i,s,q=y[...,5],y[...,4],y[...,3]
        rms=lambda v:(v.square().mean(-1)+1.e-10).sqrt()
        return t.stack((rms(q)/.005,abs(i).amax(-1)/.15,rms(i)/.1,abs(s).amax(-1)/.15,rms(s)/.09),-1)
    dc=(w[:,None,:,None]*cost(all_y)).sum(2)-cost(future)
    price=norm(dc[:,1:]-dc[:,:1]).mean()
    additional=base+.65*change+.34*price+(.0 if net.method=="nodiff" else .38)*paired
    total=portion+(0. if net.method=="history" else weight)*additional
    rms=lambda a:(a.square().mean((1,2))+1.e-12).sqrt().mean()
    values=t.stack([total,ce,state,moment,base,change,paired,price,1000*rms(mean[...,3]-future[...,3]),
              rms(mean[...,4]-future[...,4]),diff[:,-1].abs().mean(),
              (p.argmax(-1)==classes[:,-1]).float().mean()])
    return total,values.detach()


def make(name,seed):
    setup(seed)
    net=ob.Observer(name)
    return net.cuda()


@t.no_grad()
def validate(net,data):
    net.eval()
    values=[]
    for group in zip(*(x.split(BATCH) for x in data),strict=True):
        values.append(loss(net,group,1.)[1])
    net.train()
    y=t.stack(values).mean(0)
    assert t.isfinite(y).all()
    return y.tolist()


def pilot(name):
    net=make(name,6101)
    params=sum(a.numel()for a in net.parameters())
    opt=t.optim.AdamW(net.parameters(),lr=.0005,fused=True)
    checks=[]
    for L in LENGTHS:
        tag=next(k for k in LEARN if SPEC[k][2]==L)
        b=batch(tag,BATCH)
        t.cuda.synchronize()
        for k in range(3):
            start=time.perf_counter()
            opt.zero_grad(set_to_none=True)
            z,m=loss(net,b,1.)
            z.backward()
            magnitude=t.nn.utils.clip_grad_norm_(net.parameters(),3.,foreach=True)
            opt.step()
            assert t.isfinite(m).all() and t.isfinite(magnitude) and magnitude>0.
            t.cuda.synchronize()
            checks.append([L,k,float(z.detach()),float(magnitude),time.perf_counter()-start])
            print(checks[-1],flush=True)
    # Evaluation and deployment use full FP32. TF32 kernels vary with the shape of the readout.
    t.backends.cuda.matmul.allow_tf32=False
    t.backends.cudnn.allow_tf32=False
    for f in ("pilot","pilot_shift"):
        d=batch(f)
        with t.no_grad():
            x,y,u,a=d[:4]
            p,w,h=net.state(x,y)
            if f=="pilot_shift":
                for q in p,w,h:
                    t.testing.assert_close(q[::2],q[1::2],atol=2.e-6,rtol=1.e-5)
            logits,states,_,_=net.read(x,y,4)
            t.testing.assert_close(logits[:,-1].softmax(-1),p,atol=5.e-6,rtol=2.e-5)
            t.testing.assert_close(states[:,-1],w,atol=3.e-5,rtol=2.e-5)
            left=net.read(x[:,:64],y[:,:64],4)
            p2,s2,h2,g2=net.read(x[:,64:],y[:,64:],4,left[-1])
            t.testing.assert_close(p2[:,-1].softmax(-1),p,atol=2.e-5,rtol=2.e-5)
            t.testing.assert_close(s2[:,-1],w,atol=1.e-4,rtol=1.e-4)
            _,before=net.given(p,w,h,u,y[:,-1],a)
            _,after=net.given(p,w,h,u,y[:,-1],a.flip(1))
            t.testing.assert_close(before,after.flip(1),atol=5.e-5,rtol=1.e-4)
            alt=a.clone()
            alt[:,:,4:]*=-.75
            _,revised=net.given(p,w,h,u,y[:,-1],alt)
            t.testing.assert_close(before[:,:,:,:4],revised[:,:,:,:4],atol=1.e-6,rtol=0.)
    receipt=dict(method=name,parameters=params,steps=checks,code=sources(),
                 peak_mib=t.cuda.max_memory_allocated()//2**20)
    write(N/"results"/("train_pilot_"+name+".json"),receipt)
    print(name,params,receipt["peak_mib"],flush=True)


def train(name,seed):
    setup(seed)
    pilot_meta=read(N/"results"/("train_pilot_"+name+".json"))
    assert pilot_meta["code"]==sources()
    recipe=dict(name=name,seed=seed,steps=256,epochs=EPOCHS,batch=BATCH,code=sources(),
                split=sha(N/"results/split.json"),targets=sha(N/"results/targets.json"))
    path=N/"models"/f"{name}_{seed}.pt"
    resume=path.with_suffix(".resume")
    meta=path.with_suffix(".json")
    if meta.exists():
        assert read(meta)["recipe"]==recipe and sha(path)==read(meta)["sha"]
        return
    net=make(name,seed)
    opt=t.optim.AdamW(net.parameters(),lr=.00125,weight_decay=.006,fused=True)
    history=[]
    if resume.exists():
        v=t.load(resume,map_location="cpu",weights_only=True)
        assert v["recipe"]==recipe
        history=v["history"]
        net.load_state_dict(v["model"])
        opt.load_state_dict(v["optimizer"])
        del v
    val=batch(VALID[0])
    data=staging()
    tic=time.perf_counter()
    initial=history[-1]["seconds"] if history else 0.
    for epoch in range(len(history),EPOCHS):
        order=schedule(seed,epoch)
        record=[]
        for j,(L,rows) in enumerate(order):
            step=epoch*len(order)+j
            rate=.05+.475*(1+math.cos(math.pi*step/(len(order)*EPOCHS)))
            opt.param_groups[0]["lr"]=.00125*rate*min(1.,(step+1)/450.)
            opt.zero_grad(set_to_none=True)
            inputs=tuple(a.index_select(0,rows) for a in data[L])
            value,stats=loss(net,inputs,min(1.,.10+.90*step/(6*len(order))))
            value.backward()
            magnitude=t.nn.utils.clip_grad_norm_(net.parameters(),3.,foreach=True)
            opt.step()
            record.append(t.cat((stats,magnitude[None])))
        matrix=t.stack(record)
        assert t.isfinite(matrix).all() and float(matrix[:,-1].min())>0.
        scores=validate(net,val)
        history.append(dict(epoch=epoch+1,seconds=initial+time.perf_counter()-tic,
               train=matrix.mean(0).tolist(),valid=scores))
        print(name,seed,epoch+1,*[round(s,6)for s in scores[-4:]],round(history[-1]["seconds"],1),
              t.cuda.max_memory_allocated()//2**20,flush=True)
        save_torch(resume,dict(recipe=recipe,model=net.state_dict(),optimizer=opt.state_dict(),history=history))
    assert recipe["code"]==sources() and len(history)==EPOCHS
    save_torch(path,net.state_dict())
    write(meta,dict(name=name,seed=seed,recipe=recipe,fields=LABELS,curve=history,
              parameters=sum(v.numel()for v in net.parameters()),peak_mib=t.cuda.max_memory_allocated()//2**20,
              sha=sha(path),resume=sha(resume)))
    ob.fetch(name,seed)


def graph():
    from queue38 import add,test
    items={}
    code=("latent_observer38.py","latent_data38.py","latent_teacher38.py","latent_mechanics38.py","latent38.cu")
    for name in ob.METHODS:
        add(items,"nprobe_"+name,["latent_train38.py","pilot",name],
            ["latent/results/train_pilot_"+name+".json"],["n_targets"],gpu=5700,ram=3300,sources=code)
    for seed in SEEDS:
        for name in ob.METHODS:
            k=name+"_"+str(seed)
            add(items,"nmodel_"+k,["latent_train38.py","train",name,str(seed)],
                ["latent/models/"+k+"."+s for s in ("pt","json","resume")],
                ["nprobe_"+name],gpu=15100,ram=4200,disk=120,sources=code)
    print(len(items),test(items))
    write(DOC/"latent_train.json",items)


if __name__=="__main__":
    mode=sys.argv[1]
    if mode=="pilot":
        pilot(sys.argv[2])
    elif mode=="graph":
        graph()
    else:
        assert mode=="train" and int(sys.argv[3]) in SEEDS
        train(sys.argv[2],int(sys.argv[3]))
