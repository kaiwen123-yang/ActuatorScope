"""State exclusion for contact-free reference currents. All fits use the original non-contact records."""
import os
os.environ["CUBLAS_WORKSPACE_CONFIG"]=":4096:8"
from base39 import *
import tempfile
import time
import torch as t
from torch import nn
import free_data39 as data
import free_fit39 as old
import paired_fit39 as paired
from free_fit39 import STEPS,BATCH,save_torch
from jobs39 import job,run

ROOT=OUT/"exclusion"
for scope in ("fit","prediction","report","check"):
    (ROOT/scope).mkdir(exist_ok=True,parents=True)
R=ROOT/"report"
CHECK=R/"exclude_pilot.json"
LOCK=ROOT/"locked.json"
H=(0,1,6,12,24,50)
AXES=data.AXES
FOLDS=data.INNER
STATIC=[Path(m.__file__)for m in (old,data,paired)]+[CODE/"tools/r38/latent_train38.py"]


def source():
    return {**paired.source(),**signed(__file__,*STATIC)}


def start(seed):
    t.set_num_threads(1)
    t.manual_seed(seed)
    t.use_deterministic_algorithms(True)
    t.backends.cuda.matmul.allow_tf32=False
    t.backends.cudnn.allow_tf32=False


class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.before=nn.LayerNorm(64)
        self.mix=nn.Linear(64,192)
        self.out=nn.Linear(64,64)
        self.encoder=nn.Sequential(nn.LayerNorm(64),nn.Linear(64,128),nn.GELU(),nn.Linear(128,64))

    def forward(self,x,forbidden):
        n,L,_=x.shape
        q,k,v=self.mix(self.before(x)).view(n,L,3,4,16).permute(2,0,3,1,4).unbind(0)
        score=(q@k.transpose(-2,-1))*.25
        weights=score.masked_fill(forbidden,-t.inf).softmax(-1)
        merged=(weights@v).transpose(1,2).reshape(n,L,64)
        mid=x+self.out(merged)
        return mid+self.encoder(mid)


class Current(nn.Module):
    def __init__(self):
        super().__init__()
        self.input=nn.Linear(21,64)
        self.position=nn.Parameter(.02*t.randn(50,64))
        self.attend=nn.ModuleList([Block(),Block()])
        self.output=nn.Sequential(nn.LayerNorm(64),nn.Linear(64,4))
        self.register_buffer("future",t.ones(50,50,dtype=t.bool).triu(1))

    def forward(self,history):
        h=self.input(history)+self.position
        for unit in self.attend:
            h=unit(h,self.future)
        return self.output(h[:,-1])


def channels(d):
    motion=paired.visible(d,"command")
    return np.column_stack([motion,d["inputs"][:,:12]])


def tensors(d,fit):
    w=data.weights(d,fit)
    x=channels(d)
    loc=w@x[fit]
    scale=np.sqrt(w@(x[fit]-loc)**2).clip(1.e-6)
    baseline=w@d["current"][fit]
    y=d["current"][fit]-baseline
    unit=float(max(np.sqrt(w@(y*y).mean(1)),1.e-6))
    put=lambda a:t.from_numpy(np.ascontiguousarray(a,dtype="f")).cuda()
    return (put((x-loc)/scale),put(y/unit),baseline,unit),dict(center=t.tensor(loc),scale=t.tensor(scale),
                                        baseline=t.tensor(baseline),current=unit)


def window(x,idx,width):
    assert width in H
    ix=idx[:,None]+t.arange(-49,1,device=x.device)
    rows=x.index_select(0,ix.reshape(-1)).reshape(len(idx),50,20)
    rows[:,0,4:8]=0.
    can=t.arange(50,device=x.device)<(50-width)
    rows[:,:,8:]=t.where(can[None,:,None],rows[:,:,8:],0.)
    return t.cat((rows,can[None,:,None].expand(len(idx),50,1).to(x.dtype)),-1)


def name(a,s,f,h):
    return f"{a}_{s}_fold{f}_h{h:02d}"


def files(a,s,f,h):
    k=name(a,s,f,h)
    return ROOT/"prediction"/(k+".npz"),ROOT/"prediction"/(k+".json"),ROOT/"fit"/(k+".pt")


def spec(a,s,f,h):
    return dict(held=a,seed=s,fold=f,excluded=h,history=50,batch=BATCH,steps=STEPS,
                prior=sha(data.META),source=source())


def train(d,fit,test,inputs,meta,a,s,f,width,path,until):
    start(s)
    x,y,baseline,unit=inputs
    network=Current().cuda()
    begin=hashlib.sha256(b"".join(q.detach().cpu().numpy().tobytes()for q in network.parameters())).hexdigest()
    opt=t.optim.AdamW(network.parameters(),lr=.001,weight_decay=1.e-6,fused=True)
    steps=old.batches(d,fit,s,a,f)
    recipe=spec(a,s,f,width)
    first=0
    logs=[]
    if path.is_file():
        ck=t.load(path,map_location="cpu",weights_only=True)
        assert ck["spec"]==recipe and ck["start"]==begin and ck["step"]<=until
        first=ck["step"]
        logs=ck["loss"]
        network.load_state_dict(ck["network"])
        opt.load_state_dict(ck["optimizer"])
        del ck
    ix=t.from_numpy(fit).cuda()
    order=t.from_numpy(steps).cuda()
    tic=time.monotonic()
    for i in range(first,until):
        take=order[i]
        hist=window(x,ix[take],width)
        opt.zero_grad(set_to_none=True)
        output=network(hist)
        loss=(output-y[take]).square().mean()
        loss.backward()
        nn.utils.clip_grad_norm_(network.parameters(),1.,foreach=True)
        opt.step()
        logs.append(loss.detach())
        if (i+1)%128==0 or i+1==until:
            # One synchronization per checkpoint.
            vals=t.stack([v for v in logs if isinstance(v,t.Tensor)]).cpu().tolist()
            logs=[v for v in logs if not isinstance(v,t.Tensor)]+vals
            assert len(logs)==i+1 and np.isfinite(logs).all()
            save_torch(path,dict(spec=recipe,step=i+1,start=begin,network=network.state_dict(),
                      normalization=meta,optimizer=opt.state_dict(),loss=logs))
    network.eval()
    results=[]
    with t.inference_mode():
        for j in range(0,len(test),BATCH):
            use=test[j:j+BATCH]
            assert (d["uid"][use]==d["uid"][use-49]).all()
            indices=np.resize(use,BATCH) if len(use)<BATCH else use
            pred=network(window(x,t.tensor(indices,device=x.device),width))
            results.append(baseline+unit*pred[:len(use)].cpu().numpy().astype("d"))
    gap=0.
    pred=np.vstack(results)
    if width==50:
        ref=d["ref"][test].astype(bool)
        gap=float(abs(pred[ref]-pred[~ref]).max())
        assert gap<=1.e-6,gap
    report=dict(spec=recipe,shape=pred.shape,updates=until,start=begin,schedule=digest(steps),
        seconds=time.monotonic()-tic,loss_first=np.mean(logs[:128]),loss_last=np.mean(logs[-128:]),
        gap=gap,parameters=sum(v.numel()for v in network.parameters()),peak_mib=round(t.cuda.max_memory_reserved()/2**20))
    return pred,report


def pilot():
    start(6101)
    d=data.get()
    idx,gap=paired.counterpart(d)
    fit,test=data.split(d,"x",0)
    contact=np.flatnonzero(d["ref"][test]==0)[:128]
    test=np.r_[test[contact],idx[test[contact]]]
    inputs,scale=tensors(d,fit)
    x=inputs[0]
    check=[]
    row=t.tensor(test[:1],device=x.device)
    with tempfile.TemporaryDirectory(dir=ROOT/"check")as folder:
        for width in H:
            before=window(x,row,width)
            altered=x.clone()
            p=int(row[0])
            altered[p+1-width:,8:]+=7.
            np.testing.assert_array_equal(before.cpu().numpy(),window(altered,row,width).cpu().numpy())
            altered[p,0]+=1.
            assert not t.equal(before,window(altered,row,width))
            if width<50:
                altered=x.clone()
                altered[p-width,10]+=1.
                assert not t.equal(before,window(altered,row,width))
            assert int(before[0,:,-1].sum())==50-width
            path=Path(folder)/str(width)
            def call(ext,n):
                return train(d,fit,test,inputs,scale,"x",6101,0,width,path.with_suffix(ext),n)
            ref,r=call(".first",8)
            call(".resume",3)
            copy,z=call(".resume",8)
            np.testing.assert_array_equal(ref,copy)
            saved=lambda ext:t.load(path.with_suffix(ext),map_location="cpu",weights_only=True)
            u,v=saved(".first"),saved(".resume")
            assert u["loss"]==v["loss"] and all(t.equal(v["network"][k],p)for k,p in u["network"].items())
            check.append(dict(H=width,steps=8,parameters=r["parameters"],recovery=True,
                   identical=width==50,command_gap=r["gap"],visible=50-width))
            print(width,r["gap"],flush=True)
    write(CHECK,dict(source=source(),histories=len(idx),raw_command_difference=gap,checks=check))


def stage(a,s,f):
    start(s)
    assert read(CHECK)["source"]==source()
    d=data.get()
    fit,test=data.split(d,a,f)
    x,c=tensors(d,fit)
    assert (d["ref"][fit]==1).all()and(d["part"][fit]==0).all()and(d["axis"][fit]!=AXES.index(a)).all()
    assert not np.intersect1d(d["uid"][fit],d["uid"][test]).size
    for h in H:
        p,r,ck=files(a,s,f,h)
        if r.exists():
            q=read(r)
            assert q["spec"]==spec(a,s,f,h) and q["weight"]==sha(ck)and q["pred"]==sha(p)
            continue
        y,stats=train(d,fit,test,x,c,a,s,f,h,ck,STEPS)
        save(p,rows=test,estimate=y)
        write(r,dict(**stats,weight=sha(ck),pred=sha(p),train=digest(fit),query=digest(test)))
        print(a,s,f,h,stats["seconds"],stats["loss_last"],stats["gap"],flush=True)


def freeze():
    d=data.get()
    signatures={}
    curves=[]
    for a in AXES:
        for s in SEEDS:
            for f in FOLDS:
                fit,test=data.split(d,a,f)
                starts=set()
                schedules=set()
                for h in H:
                    p,r,ck=files(a,s,f,h)
                    q=read(r)
                    assert q["spec"]==spec(a,s,f,h) and q["weight"]==sha(ck)and q["pred"]==sha(p)
                    assert q["train"]==digest(fit)and q["query"]==digest(test)and q["updates"]==STEPS
                    saved=t.load(ck,map_location="cpu",weights_only=True)
                    assert saved["step"]==STEPS and len(saved["loss"])==STEPS
                    assert all(int(v["step"])==STEPS for v in saved["optimizer"]["state"].values())
                    starts.add(q["start"])
                    schedules.add(q["schedule"])
                    signatures[p.stem]=sha(r)
                    curves.append(dict(axis=a,seed=s,fold=f,withheld=h,parameters=q["parameters"],
                       start=q["loss_first"],finish=q["loss_last"],seconds=q["seconds"],
                       peak_mib=q["peak_mib"],same_command_gap=q["gap"]if h==50 else ""))
                assert len(starts)==len(schedules)==1
    assert len(curves)==270
    export(R/"exclude_fits.csv",curves)
    write(LOCK,dict(source=source(),receipts=signatures,steps=STEPS*len(curves),input=sha(data.META),
                   fits=sha(R/"exclude_fits.csv")))
    print(len(signatures),flush=True)


def graph():
    workers=[]
    for f in FOLDS:
        for a in AXES:
            for s in SEEDS:
                key=f"{a}_{s}_{f}"
                workers.append(key)
                yield job(key,["exclusion39.py","fit",a,s,f],[v for h in H for v in files(a,s,f,h)],
                  pool="gpu",inputs=[CHECK,data.META],sources=STATIC)
    yield job("freeze",["exclusion39.py","freeze"],[R/"exclude_fits.csv",LOCK],deps=workers,sources=STATIC)


if __name__=="__main__":
    cmd=sys.argv[1]
    if cmd=="pilot":
        pilot()
    elif cmd=="queue":
        run("exclusion",graph(),dict(cpu=1,gpu=4),reserve=22600,check="--check"in sys.argv)
    elif cmd=="fit":
        stage(sys.argv[2],int(sys.argv[3]),int(sys.argv[4]))
    else:
        assert cmd=="freeze"
        freeze()
