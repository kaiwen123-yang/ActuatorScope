"""Fixed-budget paired training, explicit graph replay tests and resumable epoch boundaries."""
from base39 import *
import time,math,io
import torch as t
import objective39 as loss
from objective39 import teach,model,one,config,objective
from latent_train38 import save_torch
from program_train38 import order,LENGTHS,STEPS
from core38 import SPEC
from joint39 import METHODS,MODELS
import memory_train38 as old

EPOCHS=12
PEAK=(.00012,.0007)
BATCH=loss.BATCH


def source():
    return {**old.source(), **model.servo39.source(),**signed(__file__,model.__file__,loss.__file__,
            teach.__file__,SRC/"base39.py",model.prev.__file__,model.laws37.__file__)}


def recipe(method,seed):
    p=old.model_file(model.ancestor(method),seed)
    assert sha(p)==read(p.with_suffix(".json"))["model"]
    return dict(method=method,seed=int(seed),start=sha(p),model=model.ancestor(method),
       labels=sha(teach.ROOT/"locked.json"),order_start=44,batch=BATCH,steps=STEPS,epochs=EPOCHS,
       clip=3.,warm=256,peak=list(PEAK),weight_decay=.006,graph=True,tf32=False)


def setup(method,seed):
    t.set_num_threads(1)
    t.manual_seed(seed)
    t.backends.cuda.matmul.allow_tf32=False
    t.backends.cudnn.allow_tf32=False
    t.cuda.set_per_process_memory_fraction(.185 if method=='neural' else .145)
    net=model.start(method,seed)
    base,new=[],[]
    for k,p in net.named_parameters():
        (new if k.startswith(("test.","agenda.","dense."))else base).append(p)
    opt=t.optim.AdamW([dict(params=base,lr=PEAK[0]),dict(params=new,lr=PEAK[1])],weight_decay=.006,fused=True)
    return net,opt


def mem():
    return [round(v()/2**20)for v in (t.cuda.max_memory_allocated,t.cuda.max_memory_reserved)]


def dataset():
    allsets={}
    for L in LENGTHS:
        tags=[tag for tag in teach.TRAIN if SPEC[tag][2]==L]
        n=sum(SPEC[tag][1]*4 for tag in tags)
        store=None
        at=0
        for tag in tags:
            values=one(tag)
            if store is None:
                store=[x.new_empty((n,*x.shape[1:]))for x in values]
            for a,x in zip(store,values,strict=True):
                a[at:at+len(x)].copy_(x)
            at+=len(values[0])
            del values
        assert at==n
        allsets[L]=store
    print("dataset",mem(),flush=True)
    return allsets


def gradients(net,b,coeff):
    # One static gradient buffer per parameter shared by both history lengths.
    for p in net.parameters():
        if p.grad is not None:
            p.grad.zero_()
    value,row=objective(net,b,coeff)
    value.backward()
    grad=t.nn.utils.clip_grad_norm_(net.parameters(),3.,foreach=True)
    return t.cat([row,grad[None]])


def flat(net):
    return t.cat([p.grad.reshape(-1) for p in net.parameters()])


class Repeat:
    def __init__(self,net,initial,coeff,verify=False):
        self.static=[x.clone()for x in initial]
        stream=t.cuda.Stream()
        stream.wait_stream(t.cuda.current_stream())
        with t.cuda.stream(stream):
            for _ in range(2):
                row=gradients(net,self.static,coeff)
            if verify:
                eager=row.detach().clone()
                grads=flat(net)
        t.cuda.current_stream().wait_stream(stream)
        self.g=t.cuda.CUDAGraph()
        with t.cuda.graph(self.g):
            self.row=gradients(net,self.static,coeff)
        if verify:
            self.g.replay()
            a=self.row.clone()
            x=flat(net)
            t.testing.assert_close(a,eager,rtol=1.e-4,atol=1.e-5)
            t.testing.assert_close(x,grads,rtol=.001,atol=1.e-5)
            self.g.replay()
            b=self.row.clone()
            t.testing.assert_close(a,b,rtol=1.e-4,atol=1.e-5)
            self.test=[float(abs(x-grads).max()),float(abs(a-eager).max()),float(abs(a-b).max())]

    def apply(self,src,idx=None):
        for target,a in zip(self.static,src,strict=True):
            if idx is None:
                target.copy_(a)
            else:
                t.index_select(a,0,idx,out=target)
        self.g.replay()
        return self.row.clone()


def update(num,opt,graph,arrays,idx=None):
    scale=(.05+.475*(1.+math.cos(math.pi*num/(STEPS*EPOCHS))))*min(1.,(num+1.)/256.)
    for j,group in enumerate(opt.param_groups):
        group["lr"]=PEAK[j]*scale
    stats=graph.apply(arrays,idx)
    opt.step()
    return stats


def pilot(method):
    seed=6101
    net,opt=setup(method,seed)
    coeff=config()
    # Numerical and restart testing on training records only. No fitting of evaluation hyperparameters.
    source_batches={160:one(teach.TRAIN[0],BATCH),224:one(teach.TRAIN[13],BATCH)}
    graphs={L:Repeat(net,b,coeff,True)for L,b in source_batches.items()}
    start=time.monotonic()
    for j,L in enumerate((160,224,160,224)):
        if j==2:
            # Compare the two live graphs to the eager objective after crossing both lengths.
            direct=gradients(net,source_batches[L],coeff)
            x=flat(net)
            replay=graphs[L].apply(source_batches[L])
            t.testing.assert_close(replay,direct,rtol=1.e-4,atol=1.e-5)
            t.testing.assert_close(flat(net),x,rtol=.001,atol=1.e-5)
            buf=io.BytesIO()
            t.save([net.state_dict(),opt.state_dict()],buf)
        a=update(j,opt,graphs[L],source_batches[L])
        assert a.isfinite().all()and a[-1]>0 and len(a)==len(loss.FIELDS)+1
        if j==2:
            before=[p.detach().clone()for p in net.parameters()]
            buf.seek(0)
            state,optim=t.load(buf,weights_only=True,map_location="cpu")
            net.load_state_dict(state)
            opt.load_state_dict(optim)
            b=update(j,opt,graphs[L],source_batches[L])
            dist=max(float(abs(x-y.detach()).max())for x,y in zip(before,net.parameters(),strict=True))
            t.testing.assert_close(a,b,rtol=.001,atol=1.e-5)
            assert dist<1.e-5
        print(method,L,j,a[0].item(),mem(),flush=True)
    t.cuda.synchronize()
    record=dict(source=source(),recipe=recipe(method,seed),resume_max=dist,
       capture={str(L):x.test for L,x in graphs.items()},mib=mem(),seconds=time.monotonic()-start,
       parameters=sum(x.numel()for x in net.parameters()))
    write(MODELS/("pilot_"+method+".json"),record)
    print(record["capture"],dist,flush=True)


@t.inference_mode()
def valid(net,x,coeff):
    net.eval()
    stats=t.stack([objective(net,b,coeff)[1]for b in zip(*(v.split(BATCH)for v in x),strict=True)])
    assert t.isfinite(stats).all()
    net.train()
    return stats.mean(0).tolist()


def learn(method,seed):
    assert method in METHODS and seed in SEEDS
    assert read(MODELS/("pilot_"+method+".json"))["source"]==source()
    f,resume,stamp=model.files(method,seed)
    spec=recipe(method,seed)
    code=source()
    if stamp.exists():
        r=read(stamp)
        assert r["model"]==sha(f)and r["resume"]==sha(resume)and r["recipe"]==spec and r["source"]==code
        return
    net,opt=setup(method,seed)
    coeff=config()
    curve=[]
    if resume.exists():
        record=t.load(resume,map_location="cpu",weights_only=True)
        assert record["recipe"]==spec and record["source"]==code
        net.load_state_dict(record["model"])
        opt.load_state_dict(record["opt"])
        curve=record["curve"]
        del record
        print("restart",len(curve),flush=True)
    data=dataset()
    monitor=one(teach.VALID)
    graphs={L:Repeat(net,[x[:BATCH]for x in b],coeff)for L,b in data.items()}
    begin=time.monotonic()
    prior=curve[-1]["elapsed"]if curve else 0.
    for ep in range(len(curve),EPOCHS):
        batch=[]
        for j,(L,idx)in enumerate(order(seed,ep+44)):
            stats=update(ep*STEPS+j,opt,graphs[L],data[L],idx)
            batch.append(stats)
            if (j+1)%64==0:
                agg=t.stack(batch[-64:])
                assert agg.isfinite().all() and agg[:,-1].min()>0
                print(method,seed,ep+1,j+1,round(float(agg[:,0].mean()),5),round(time.monotonic()-begin,2),mem(),flush=True)
        assert len(batch)==STEPS
        val=valid(net,monitor,coeff)
        curve.append(dict(epoch=ep+1,train=t.stack(batch).mean(0).tolist(),valid=val,
                          elapsed=prior+time.monotonic()-begin))
        save_torch(resume,dict(recipe=spec,source=code,model=net.state_dict(),opt=opt.state_dict(),curve=curve))
        print("epoch",ep+1,round(val[0],5),round(val[10],5),round(val[14],5),flush=True)
    assert code==source() and spec==recipe(method,seed)
    save_torch(f,net.state_dict())
    write(stamp,dict(recipe=spec,source=code,model=sha(f),resume=sha(resume),steps=EPOCHS*STEPS,curve=curve,
          fields=loss.FIELDS,parameters=sum(x.numel()for x in net.parameters()),mib=mem()))
    model.fetch(method,seed)


if __name__=="__main__":
    if sys.argv[1]=="pilot":
        pilot(sys.argv[2])
    else:
        learn(sys.argv[1],int(sys.argv[2]))
