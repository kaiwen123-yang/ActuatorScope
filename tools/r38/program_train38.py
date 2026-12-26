"""Matched controller-mechanism interaction training. Whole four-arm parents never split."""
import sys,time,math
from pathlib import Path
import numpy as np
import torch as t
from torch.nn import functional as F
from core38 import D,DOC,SRC,SEEDS,SPEC,read,write,sha,load,signed
from program_data38 import U,S,TRAIN,PILOT,VALID,data
import program_observer38 as net
import program_check38 as checks
from latent_train38 import save_torch,norm
from queue38 import add,test

BATCH=512
EPOCHS=32
STEPS=256
LENGTHS=(160,224)
FIELDS=("objective","mech_class","state","moment","program","program_class",
        "q10_mrad","torque10_Nm","q50_mrad","torque50_Nm","external_MAE",
        "mode_correct","load_effect","drive_effect","command_effect","price")


def source():
    return dict(**checks.sign(),**signed(__file__,SRC/"program_data38.py",SRC/"latent_train38.py"))


def setup(seed):
    t.set_num_threads(1)
    t.manual_seed(seed)
    t.backends.cuda.matmul.allow_tf32=True
    t.backends.cudnn.allow_tf32=True
    t.cuda.set_per_process_memory_fraction(.16)


def one(tag,limit=None):
    assert tag in (*TRAIN,PILOT,VALID)
    x,y=data(tag),data(tag,True)
    vals=(net.features(x),x["packet"].astype("f"),x["cmd"][:,-1].astype("f"),
          x["open"].astype("f"),y["gold"],y["action"],y["long"],y["target"],y["classes"],y["program"])
    assert all(np.isfinite(v).all()for v in vals)
    return tuple(t.from_numpy(np.ascontiguousarray(v[:limit])).cuda()for v in vals)


def datasets():
    results={}
    for length in LENGTHS:
        tags=[k for k in TRAIN if SPEC[k][2]==length]
        n=sum(SPEC[k][1] for k in tags)*4
        arrays=None
        now=0
        for tag in tags:
            values=one(tag)
            if arrays is None:
                arrays=[x.new_empty((n,*x.shape[1:]))for x in values]
            for v,w in zip(values,arrays,strict=True):
                w[now:now+len(v)].copy_(v)
            now+=len(values[0])
        assert now==n and n%BATCH==0
        results[length]=arrays
        print("loaded",length,n,flush=True)
    return results


def order(seed,epoch):
    rng=np.random.default_rng([3804500,seed,epoch])
    rows=[]
    for length in LENGTHS:
        n=sum(SPEC[k][1]for k in TRAIN if SPEC[k][2]==length)
        a=(rng.permutation(n)[:,None]*4+np.arange(4)).reshape(-1,BATCH)
        assert np.array_equal(np.sort(a.ravel()),np.arange(n*4))
        rows.extend((length,item)for item in t.from_numpy(a).cuda().unbind(0))
    rng.shuffle(rows)
    assert len(rows)==STEPS
    return rows


def contrasts(err):
    # [parent, program, mechanical history, action relative to zero, time, channel]
    change=(err[:,1:]-err[:,:1]).unflatten(0,(-1,2,2))
    mechanical=change[:,:,1]-change[:,:,0]
    program=change[:,1]-change[:,0]
    return norm(change).mean(),norm(mechanical).mean(),norm(program).mean()


def trajectory(model,belief,last,rx,u,truth):
    w,worlds=model.given(*belief,last,rx,u)
    y=(worlds*w[:,None,:,None,None]).sum(2)
    err=(y-truth)/model.step_scale
    change,physical,program=contrasts(err)
    def price(a):
        q,s,i=a[...,3],a[...,4],a[...,5]
        rms=lambda x:(x.square().mean(-1)+1.e-10).sqrt()
        return t.stack((rms(q)/.005,abs(i).amax(-1)/.15,rms(i)/.10,abs(s).amax(-1)/.15,rms(s)/.09),-1)
    excess=(price(worlds)*w[:,None,:,None]).sum(2)-price(truth)
    cost=norm(excess[:,1:]-excess[:,:1]).mean()
    total=norm(err).mean()+.65*change+.34*cost
    if model.method!="nodiff":
        total=total+.19*(physical+program)
    with t.no_grad():
        rms=lambda x:x.square().mean((1,2)).sqrt().mean()
        metrics=(1000.*rms(y[...,3]-truth[...,3]),rms(y[...,4]-truth[...,4]))
    return total,metrics,t.stack([physical,program,change,cost]).detach()


def objective(model,b,weight):
    x,packet,last,short,y,long,y50,truth,target,theta=b
    logits,z,context,drive,observed=model.observe(x,packet,True)
    assert drive.shape==theta.shape and z.shape[:-2]==target.shape
    p=logits.softmax(-1)
    roles=target.long()
    mean=lambda a:.35*a.mean()+.65*a[:,-1].mean()
    assigned=z.gather(2,roles[...,None,None].expand(-1,-1,1,24)).squeeze(2)
    ce=mean(-logits.log_softmax(-1).gather(2,roles[...,None]).squeeze(-1))
    state=mean(norm((assigned-truth)/model.units).mean(-1))
    ext=(z[...,23]*p).sum(2)-truth[...,23]
    moment=mean((ext/.04).square())
    obs=mean(F.binary_cross_entropy_with_logits(observed,theta[...,6],reduction="none"))
    effect=mean(norm((drive[...,:6]-theta[...,:6])/model.device_units[:6]).mean(-1))
    aux=ce+4.*state+.45*moment
    if model.method!="implicit":
        aux=aux+.55*obs+1.25*effect
    belief=model.collapse(p[:,-1],z[:,-1],context[:,-1],drive[:,-1])
    a,m,tr=trajectory(model,belief,last,packet[:,-1],short,y)
    c,n,fr=trajectory(model,belief,last,packet[:,-1],long,y50)
    loss=aux+weight*(a+c)
    with t.no_grad():
        stats=t.stack((loss,ce,state,moment,effect,obs,*m,*n,ext[:,-1].abs().mean(),
                       ((observed[:,-1]>0)==theta[:,-1,6].bool()).float().mean(),*((tr+fr)*.5).unbind()))
    return loss,stats


def pilot(method):
    setup(6101)
    model=net.Joint(method).cuda()
    opt=t.optim.AdamW(model.parameters(),lr=.0004,weight_decay=.006,fused=True)
    tests=[]
    for history in LENGTHS:
        x=one(next(k for k in TRAIN if SPEC[k][2]==history),BATCH)
        for j in range(3):
            opt.zero_grad(set_to_none=True)
            tic=time.perf_counter()
            a,b=objective(model,x,.9)
            a.backward()
            size=t.nn.utils.clip_grad_norm_(model.parameters(),3.,foreach=True)
            assert size>0 and t.isfinite(size) and t.isfinite(b).all()
            program_grad=float(sum((p.grad**2).sum()for p in model.drive.parameters()).sqrt())
            assert program_grad>0.
            opt.step()
            tests.append(dict(length=history,loss=float(a.detach()),norm=float(size),program_grad=program_grad,
                       wall=time.perf_counter()-tic))
            print(method,tests[-1],flush=True)
    # Exact identification of the contrast axes by a synthetic interaction.
    a=t.zeros((8,2,3,6),device="cuda").view(2,2,2,2,3,6)
    a[:,1,:,1]=1.
    _,m,q=contrasts(a.flatten(0,2))
    assert not m and q>0
    a.zero_()
    a[:,:,1,1]=1.
    _,m,q=contrasts(a.flatten(0,2))
    assert not q and m>0
    write(S/f"pilot_{method}.json",dict(version=source(),steps=tests,parameters=sum(p.numel()for p in model.parameters()),
          peak_mib=t.cuda.max_memory_allocated()//2**20))


@t.no_grad()
def monitor(model,x):
    model.eval()
    a=t.stack([objective(model,b,1.)[1]for b in zip(*(q.split(256)for q in x),strict=True)])
    assert t.isfinite(a).all()
    model.train()
    return a.mean(0).tolist()


def train(method,seed):
    setup(seed)
    assert method in net.METHODS and seed in SEEDS
    assert read(S/"precision.json")["code"]==checks.sign()
    assert read(S/f"pilot_{method}.json")["version"]==source()
    f=U/"models"/f"{method}_{seed}.pt"
    stamp=f.with_suffix(".json")
    resume=f.with_suffix(".resume")
    recipe=dict(method=method,seed=seed,batch=BATCH,steps=STEPS,epochs=EPOCHS,
               version=source(),split=sha(S/"split.json"))
    if stamp.exists():
        a=read(stamp)
        assert sha(f)==a["weights"] and a["recipe"]==recipe and sha(resume)==a["checkpoint"]
        return
    model=net.Joint(method).cuda()
    opt=t.optim.AdamW(model.parameters(),lr=.00125,weight_decay=.006,fused=True)
    curve=[]
    if resume.exists():
        r=t.load(resume,map_location="cpu",weights_only=True)
        assert r["recipe"]==recipe
        model.load_state_dict(r["model"])
        opt.load_state_dict(r["opt"])
        curve=r["curve"]
        del r
    validation=one(VALID)
    db=datasets()
    tic=time.perf_counter()
    base=curve[-1]["elapsed"]if curve else 0.
    for e in range(len(curve),EPOCHS):
        records=[]
        for i,(length,rows)in enumerate(order(seed,e)):
            count=e*STEPS+i
            rate=.05+.475*(1.+math.cos(math.pi*count/(STEPS*EPOCHS)))
            opt.param_groups[0]["lr"]=.00125*rate*min(1.,(count+1.)/450.)
            opt.zero_grad(set_to_none=True)
            x=tuple(v.index_select(0,rows) for v in db[length])
            objective0,r=objective(model,x,min(1.,.10+.90*count/(6*STEPS)))
            objective0.backward()
            size=t.nn.utils.clip_grad_norm_(model.parameters(),3.,foreach=True)
            opt.step()
            records.append(t.cat([r,size[None]]))
        values=t.stack(records)
        assert values.shape==(STEPS,len(FIELDS)+1) and t.isfinite(values).all() and values[:,-1].min()>0.
        valid=monitor(model,validation)
        curve.append(dict(epoch=e+1,train=values.mean(0).tolist(),valid=valid,elapsed=base+time.perf_counter()-tic))
        save_torch(resume,dict(model=model.state_dict(),opt=opt.state_dict(),recipe=recipe,curve=curve))
        print(method,seed,e+1,np.round(valid[6:12],6).tolist(),round(curve[-1]["elapsed"],1),
              t.cuda.max_memory_allocated()//2**20,flush=True)
    assert recipe["version"]==source()
    save_torch(f,model.state_dict())
    write(stamp,dict(recipe=recipe,curve=curve,fields=FIELDS,parameters=sum(p.numel()for p in model.parameters()),
             steps=STEPS*EPOCHS,peak_mib=t.cuda.max_memory_allocated()//2**20,weights=sha(f),checkpoint=sha(resume)))
    net.fetch(method,seed)


def graph():
    tasks={}
    files=tuple(Path(f).name for f in source())
    add(tasks,"up_precision",["program_check38.py"],["program/results/precision.json"],
        ["up_separate"],gpu=4000,ram=3500,sources=files)
    for method in net.METHODS:
        add(tasks,"up_check_"+method,["program_train38.py","pilot",method],
            [f"program/results/pilot_{method}.json"],["up_precision"],gpu=5200,ram=3500,sources=files)
        for s in SEEDS:
            token=method+"_"+str(s)
            add(tasks,"up_fit_"+token,["program_train38.py","train",method,str(s)],
                ["program/models/"+token+"."+e for e in ("pt","resume","json")],
                ["up_check_"+method],gpu=12800,ram=4600,disk=120,sources=files)
    base=read(DOC/"program_data.json")
    print("joint",len(tasks),test({**base,**tasks})-test(base))
    write(DOC/"program_training.json",tasks)


if __name__=="__main__":
    if sys.argv[1]=="graph":
        graph()
    elif sys.argv[1]=="pilot":
        pilot(sys.argv[2])
    elif sys.argv[1]=="train":
        train(sys.argv[2],int(sys.argv[3]))
    else:
        raise ValueError(sys.argv[1])
