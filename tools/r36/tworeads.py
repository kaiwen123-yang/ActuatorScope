"""D19. Independent local horizon readout, paired with the unchanged M trajectory head."""
import torch as t
from itertools import product
from concurrent.futures import ProcessPoolExecutor
from common import *
import pilot, simple as b, increment, longrun as lr, decorrelate as dc, roll
from evidence import CI
ROOT=RUN/"dr/d19"
ROOT.mkdir(parents=True,exist_ok=True)

def stream(batch,ix):
    x,d,y=lr.label(batch,ix)
    u=batch[1][ix[:,0]]
    return x,u,d,y[...,1].abs().amax(1),batch[-1][ix[:,0]]

def setup():
    pilot.DEVICE="cpu"
    train=pilot.sample("H_train")
    test=pilot.sample("H_validation")
    ix=t.tensor(roll.select())
    off=0;starts=[]
    for f in sorted((DATA/"h/dev108/train").glob("*/command.npz")):
        with np.load(f) as a:
            ids=windows(a["t_ns"]*1e-9,a["q_rad"],a["current_A_sdk"],a["goal_rad"],
                        a["valid"],a["segment"],.075,a["submitted_ns"]*1e-9,.05)[3]
        k=0
        while k+16<=len(ids):
            if ids[k+15]-ids[k]==15:
                starts.append(k+off)
                k+=16
            else:k+=1
        off+=len(ids)
    seg=t.tensor(starts)[:,None]+t.arange(16)
    check(off==len(train[-1]) and t.all(train[-1][seg]==train[-1][seg[:,:1]]).item(),"H segments")
    np.testing.assert_allclose(train[0][seg[:,0]].numpy(),b.load("train")[0])
    return train,stream(train,seg),stream(test,ix)

def inputs(x,u,d,plan):
    z=b.make(x.numpy().astype(float),u[:,:,1].numpy().astype(float))["combined"]
    if not plan:return z
    path=d.transpose(1,2).numpy().astype(float)
    return np.concatenate([z,path,np.abs(path),np.abs(path.cumsum(2))],2)

def local(x,y,n):
    keep=np.arange(len(y))<n
    a=increment.norm(x,keep)
    return increment.local(a,y,keep)[~keep].clip(min=0)

@t.inference_mode()
def run(job):
    n,s=job
    t.set_num_threads(1)
    f=ROOT/f"{n}_{s}.npz"
    if f.exists():
        check(np.load(f)["digest"].item()==sha(Path(__file__)),"code")
        return n,s
    train,tr,va=setup()
    family=np.load(DATA/"families_train.npz")["family"]
    fit,ids=pilot.choose(train[-1],family,n,s)
    mask=t.isin(tr[-1],t.tensor(ids))
    x,u,d,y,rec=[t.cat((a[mask],v)) for a,v in zip(tr,va)]
    nt=int(mask.sum())
    sx,su,sy=pilot.scales(train,fit)
    X=(x/sx[:,None]).clamp(-12,12)
    U=(u/su).clamp(-12,12)
    state=pilot.odds(x)[0]
    y=y.numpy().astype(float)
    check(len(y)-nt==367 and len(t.unique(tr[-1][mask]))==n*12,"records")
    design={k:inputs(x,u,d,k=="plan") for k in ("cut","plan")}
    out={}
    def score(key,p,trajectory=None):
        rows=[]
        for i in range(12):
            k=(rec[nt:]==i).numpy()
            row=b.metrics(p[k],y[nt:][k])
            rows.append(row[:4])
        out[key]=np.array(rows)
        if trajectory is not None:
            out[key+"_conflict"]=np.array([np.mean((p+1.e-6)<trajectory),np.mean((trajectory-p).clip(min=0))*1e3])
    for tag,z in design.items():
        score(tag,local(z,y,nt))
    for m,arm in product(("signed","plain"),increment.ARMS):
        net=increment.frozen(m,s,arm)
        features=t.cat([net(X[i:i+128],U[i:i+128],state[i:i+128]) for i in range(0,len(x),128)])
        prefix=m+"_"+arm
        floor=None
        if arm!="random":
            original,split=dc.get(m,s,arm,n)
            check(ids.tolist()==split[0],"paired")
            path=(dc.D if arm=="rotate" else lr.DEST)/f"{m}_{s}_{arm}_{n}.pt"
            head=pilot.Head(6)
            head.load_state_dict(t.load(path,map_location="cpu",weights_only=True)["head"])
            zz=lr.unroll(net,head.eval(),x[nt:],d[nt:],(sx,su,sy))
            floor=zz[...,1].abs().amax(1).numpy()
            score(prefix+"_state",floor)
            out[prefix+"_diff"]=np.array(np.abs(out[prefix+"_state"][:,1]-original[-1,:,2]*1000).max())
        # The risk head consumes only the cut representation, optionally the nominal plan.
        for tag,z in design.items():
            p=local(np.concatenate([z,features.numpy().astype(float)],2),y,nt)
            score(prefix+"_"+tag,p,floor if tag=="plan" else None)
            if tag=="plan" and floor is not None:
                score(prefix+"_max",np.maximum(p,floor))
    save(f,**out,digest=np.array(sha(Path(__file__))),blocks=np.array(nt))
    print("completed",n,s,nt,flush=True)
    return n,s

def summary():
    groups={}
    for n in (1,2,4,8):
        files=[np.load(ROOT/f"{n}_{s}.npz") for s in SEEDS]
        check(all(f["digest"].item()==sha(Path(__file__)) for f in files),"receipt")
        val={k:np.stack([f[k] for f in files]) for k in files[0].files if k!="digest"}
        a={k:v for k,v in val.items() if v.shape==(3,12,4)}
        check(len(a)==30 and all(np.isfinite(v).all() for v in val.values()),"results")
        pairs={}
        for m,tag in product(("plain","signed"),("plan","cut","max")):
            target=m+"_T6_"+tag
            for k in ("plan",m+"_T6_state",m+"_T5_"+tag,m+"_rotate_"+tag):
                pairs[target+"_over_"+k]=CI(a[k]-a[target])
            if tag!="max":pairs[target+"_over_random"]=CI(a[m+"_random_"+tag]-a[target])
        for tag in ("plan","cut","max"):pairs["signed_over_plain_"+tag]=CI(a["plain_T6_"+tag]-a["signed_T6_"+tag])
        groups[str(12*n)]=dict(means={k:v.mean((0,1)).tolist() for k,v in a.items()},
           conflicts={k:v.mean(0).tolist() for k,v in val.items() if k.endswith("_conflict")},pairs=pairs,
           max_cpu_diff_mA=max(float(v.max()) for k,v in val.items() if k.endswith("_diff")),train_blocks=val["blocks"].tolist())
    report("d19",groups=groups,files=12,blocks=367,columns=["per_axis_mA","all_mA","noJ3_mA","under_mA"])
if __name__=="__main__":
    verify()
    with ProcessPoolExecutor(int(os.environ.get("AS_WORKERS",12))) as pool:
        print(list(pool.map(run,product((1,2,4,8),SEEDS))))
    summary()
