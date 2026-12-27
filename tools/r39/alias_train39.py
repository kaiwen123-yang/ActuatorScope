"""Train the law-aware continuation with complete pairs. Validation never selects the stopping point."""
from base39 import *
import io,math,time
import torch as t
import alias_model39 as p
import alias_features39 as f
import alias_data39 as d
import alias_labels39 as labels
from alias_data39 import F,TRAIN,VALID,TEST,PILOT,CUTS,PHASE
from latent_train38 import save_torch

EPOCHS=24
BATCH=128
STEPS=64
FIELDS=("loss","mode_loss","external_mae_Nm","amplitude_mae_Nm","mode_brier","q_mrad",
       "shaft_Nm","burden_loss","interaction","state_loss")


def source():
    return {**p.recipe(),**signed(__file__,labels.__file__,d.__file__,f.__file__,SRC/"base39.py")}


def spec(method,seed):
    return dict(method=method,seed=seed,peak=.001,clip=3.,warm=128,weight_decay=.003,epochs=EPOCHS,
        steps=STEPS,batch=BATCH,root=sha(f.manifest(seed)),labels={k:sha(labels.paths(k)[1])for k in (*TRAIN,*VALID)})


def flatten(v):
    # (cut, 2n, ...) -> (parent, cut, law, ...)
    x=v.reshape(3,len(v[0])//2,2,*v.shape[2:]).swapaxes(0,1)
    return x.reshape(-1,*v.shape[2:])


def pieces(tag,seed):
    assert tag not in TEST
    visible=f.load_features(tag,seed)
    truth=labels.get(tag)
    known=d.get(tag,True)
    n=len(known["load"])
    extra=np.repeat(known["load"],6)
    role=np.tile(np.array([1.,0.]),n*3)
    same=np.repeat(truth["identical"].T.reshape(-1),2)
    fast=np.stack([known["x"][:,arm,cut-160,:8]for arm,cut in CUTS])
    for j,(arm,cut) in enumerate(CUTS):
        fast[j,:,7]+=(known["x"][:,arm,cut-160,8]-fast[j,:,7])*known["z"][:,11]
    return (*[flatten(v)for v in p.features(visible)],flatten(truth["sequence"]),
            extra,role,same,flatten(fast))


def dataset(tags,seed):
    total=sum(d.SPEC[k][1]*6 for k in tags)
    arrays=None
    pos=0
    for tag in tags:
        values=pieces(tag,seed)
        if arrays is None:
            arrays=[t.empty((total,*v.shape[1:]),device="cuda",dtype=t.bool if v.dtype==bool else t.float32)for v in values]
        n=len(values[0])
        for a,b in zip(arrays,values,strict=True):
            assert np.isfinite(b).all() and len(b)==n
            a[pos:pos+n].copy_(t.as_tensor(np.ascontiguousarray(b)))
        pos+=n
    assert pos==total
    return arrays


def draw(seed,epoch,n=8192):
    rng=np.random.default_rng([3907001,seed,epoch])
    order=rng.permutation(n)
    roll=np.argsort(rng.random((n,15)),axis=1)[:,:4]+2
    ix=(6*order[:,None]+np.arange(6)).reshape(-1)
    motion=np.repeat(np.column_stack([np.zeros(n,dtype=np.int64),roll]),6,0)
    assert not motion[:,0].any()and (motion[:,1:]>1).all()
    return t.from_numpy(ix).cuda(),t.from_numpy(motion).cuda()


def select(arrays,menu,rows,choices):
    x=p.take(arrays[:len(p.VISIBLE)],rows)
    y,a,role,mask,state=arrays[len(p.VISIBLE):]
    chosen=y[rows[:,None],choices]
    return x,menu[choices],chosen,a[rows],role[rows],mask[rows],state[rows]


def setup(method,seed):
    t.manual_seed(seed)
    t.set_num_threads(1)
    t.backends.cuda.matmul.allow_tf32=False
    t.backends.cudnn.allow_tf32=False
    t.cuda.set_per_process_memory_fraction(.065)
    net=p.Model(method).cuda()
    opt=t.optim.AdamW(net.parameters(),lr=.001,weight_decay=.003,fused=True)
    return net,opt,t.from_numpy(labels.menu()).cuda()


def update(net,opt,batch,i):
    rate=.001*(.05+.475*(1.+math.cos(math.pi*i/(STEPS*EPOCHS))))*min(1.,(i+1.)/128.)
    opt.param_groups[0]["lr"]=rate
    opt.zero_grad(set_to_none=True)
    value,record=p.loss(net,*batch)
    value.backward()
    n=t.nn.utils.clip_grad_norm_(net.parameters(),3.,foreach=True)
    opt.step()
    return t.cat((record,n[None]))


@t.inference_mode()
def check(net,batch):
    net.eval()
    x,cmd,_,_,_,_,_=batch
    p0,logit,rho,_,w,path,est,cost,delta=net(x,cmd)
    assert t.isfinite(path).all() and t.isfinite(cost).all()
    assert (path[:,:,:,0]==path[:,:1,:,0]).all()
    t.testing.assert_close(w.sum(1),t.ones_like(rho),rtol=0.,atol=1.e-6)
    assert not delta[:,0].count_nonzero()
    if net.kind not in ("direct","ungated"):
        mask=x[-1][:,0]==0
        assert (p0[mask]==.5).all()
    alt=cmd.clone()
    alt[:,:,8:]*=-.52
    y=net(x,alt)[5]
    assert (path[:,:,:,:8]==y[:,:,:,:8]).all()
    same=batch[5]
    assert (same[::2]==same[1::2]).all()
    assert t.equal(est[::2][same[::2]],est[1::2][same[1::2]])
    net.train()


def pilot(method,seed):
    net,opt,menu=setup(method,seed)
    arrays=dataset([PILOT],seed)
    idx,choices=draw(seed,0,64)
    batch=select(arrays,menu,idx,choices)
    check(net,batch)
    start=time.monotonic()
    stats=[]
    for i in range(4):
        if i==2:
            buf=io.BytesIO()
            t.save([net.state_dict(),opt.state_dict()],buf)
        out=update(net,opt,batch,i)
        assert t.isfinite(out).all()and out[-1]>0
        if i==2:
            params=[v.detach().clone()for v in net.parameters()]
            buf.seek(0)
            a,b=t.load(buf,weights_only=True,map_location="cpu")
            net.load_state_dict(a)
            opt.load_state_dict(b)
            again=update(net,opt,batch,i)
            t.testing.assert_close(out,again,atol=1.e-5,rtol=.001)
            gap=max(float(abs(a-b.detach()).max())for a,b in zip(params,net.parameters()))
            assert gap<1.e-5
        stats.append(float(out[0]))
    check(net,batch)
    write(F/"state"/f"pilot_{method}.json",dict(source=source(),seed=seed,method=method,loss=stats,
           restore=gap,parameters=sum(v.numel()for v in net.parameters()),elapsed=time.monotonic()-start))
    print(method,stats,gap,sum(v.numel()for v in net.parameters()),flush=True)


@t.inference_mode()
def watch(net,data,menu):
    net.eval()
    records=[]
    # The complete validation set is monitored with the same candidate subset across methods and epochs.
    ix,choice=draw(0,0,len(data[0])//6)
    for a,b in zip(ix.split(BATCH*6),choice.split(BATCH*6),strict=True):
        records.append(p.loss(net,*select(data,menu,a,b))[1])
    net.train()
    z=t.stack(records)
    assert t.isfinite(z).all()
    return z.mean(0).tolist()


def train(method,seed):
    assert method in p.METHODS and seed in SEEDS
    net,opt,menu=setup(method,seed)
    version=source()
    recipe=spec(method,seed)
    assert read(F/"state"/f"pilot_{method}.json")["source"]==version
    weight,checkpoint,receipt=p.files(method,seed)
    if receipt.exists():
        z=read(receipt)
        assert z["source"]==version and z["spec"]==recipe and z["weight"]==sha(weight)and z["resume"]==sha(checkpoint)
        return
    curve=[]
    if checkpoint.exists():
        record=t.load(checkpoint,map_location="cpu",weights_only=True)
        assert record["source"]==version and record["spec"]==recipe
        curve=record["curve"]
        net.load_state_dict(record["model"])
        opt.load_state_dict(record["opt"])
        del record
    monitor=dataset(VALID,seed)
    db=dataset(TRAIN,seed)
    tic=time.monotonic()
    elapsed=curve[-1]["elapsed"]if curve else 0.
    for ep in range(len(curve),EPOCHS):
        idx,choices=draw(seed,ep)
        report=[]
        for i,(key,plans)in enumerate(zip(idx.split(BATCH*6),choices.split(BATCH*6),strict=True)):
            batch=select(db,menu,key,plans)
            report.append(update(net,opt,batch,ep*STEPS+i))
        x=t.stack(report)
        assert x.shape==(STEPS,len(FIELDS)+1) and t.isfinite(x).all()and x[:,-1].min()>0
        v=watch(net,monitor,menu)
        curve.append(dict(epoch=ep+1,train=x.mean(0).tolist(),valid=v,elapsed=elapsed+time.monotonic()-tic))
        save_torch(checkpoint,dict(spec=recipe,source=version,model=net.state_dict(),
                   opt=opt.state_dict(),curve=curve))
        print(method,seed,ep+1,round(v[0],5),round(v[2],5),round(v[5],5),
            round(t.cuda.max_memory_reserved()/2**20),round(curve[-1]["elapsed"],1),flush=True)
    assert recipe==spec(method,seed)and source()==version
    save_torch(weight,net.state_dict())
    write(receipt,dict(spec=recipe,source=version,weight=sha(weight),resume=sha(checkpoint),curve=curve,updates=EPOCHS*STEPS,
         parameters=sum(v.numel()for v in net.parameters()),peak_reserved_mib=round(t.cuda.max_memory_reserved()/2**20)))


if __name__=="__main__":
    if sys.argv[1]=="pilot":
        for method in p.METHODS:
            pilot(method,6101)
    else:
        train(sys.argv[1],int(sys.argv[2]))
