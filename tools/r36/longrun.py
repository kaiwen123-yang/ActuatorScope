"""Four-step differentiable feedback replay, paired source-replacement and time-shift controls."""
import argparse,sys,time
from itertools import product
from common import *
import pilot,roll
import torch as th
from torch.nn import functional as F
from pilot import Shared,Head
BUDGET=(1,2,4,8)
ARMS={"clean":("T5","T5-X"),"withK":("T6","Ktime")}
NSTEP=320
BATCH=384
DEST=RUN/"models/long"
DEST.mkdir(exist_ok=True)

def signature():
    return {k:sha(Path(__file__).with_name(k+".py")) for k in ("common","pilot","roll","longrun")}

def starts(part):
    full=[];total=0
    for f in sorted((DATA/"h/dev108"/part).glob('*/command.npz')):
        with np.load(f,allow_pickle=False) as a:
            _,_,_,ix=windows(a["t_ns"]*1e-9,a["q_rad"],a["current_A_sdk"],a["goal_rad"],
                    a["valid"],a["segment"],.075,a["submitted_ns"]*1e-9,.05)
        valid=np.flatnonzero(ix[3:]-ix[:-3]==3)
        full.extend(total+valid);total+=len(ix)
    check(total==45812,"H108")
    return th.tensor(full,device="cuda")

def source(variant,seed,arm,small):
    tag={"T5":"P","T5-X":"PX","T6":"Kplus","Ktime":"root"}[arm]
    f=RUN/"models"/f"{variant}_{seed}_{tag}.pt"
    src=th.load(f,map_location="cpu",weights_only=True)
    check(src["sig"]["code"]==sha(Path(pilot.__file__)),"source code")
    allowed={"S","P"}|{"T5":set(),"T5-X":{"PX"},"T6":{"K"},"Ktime":set()}[arm]
    check(set(src["sig"]["sources"])==allowed,"source membership")
    for k,h in src["sig"]["sources"].items():check(sha(DATA/(k+".npz"))==h,"source identity")
    identity={"base":sha(f)}
    if arm!="Ktime":return src["state"],identity
    identity["K"]=sha(DATA/"K.npz")
    cache=DEST/f"negative_{variant}_{seed}.pt"
    if cache.exists() and not small:
        data=th.load(cache,map_location="cpu",weights_only=True)
        check(data["lineage"]==identity and data["code"]==signature(),"negative lineage")
        return data["state"],identity
    k,_,r=pilot.panel("K")
    x,u,s,y=k
    wrong=y.clone()
    for label in r.unique():
        ids=(r==label).nonzero().flatten()
        wrong[ids]=y[ids.roll(len(ids)//2)]
    check(not th.equal(wrong,y),"sham labels")
    sets={"S":(pilot.panel("S")[0],None),"K":((x,u,s,wrong),None)}
    net=Shared(variant).cuda();net.load_state_dict(src["state"])
    pilot.seed_all(seed+100);head=Head(1).cuda()
    seq=["S" if j%2 else "K" for j in range(2 if small else pilot.ADD)]
    pilot.fit(net,head,sets,seq,128 if small else pilot.SRC_BATCH,seed+200)
    if not small:
        tmp=cache.with_suffix(".part")
        th.save(dict(state=pilot.cpu_state(net),lineage=identity,code=signature()),tmp);tmp.replace(cache)
    return pilot.cpu_state(net),identity

def unroll(net,head,x,delta,scale):
    sx,su,sy=scale
    preds=[]
    for d in delta.unbind(1):
        u=th.stack([d+x[:,:,-1,1],d,x[:,:,-1,3],th.full_like(d,.05)],-1)
        z=net((x/sx[:,None]).clamp(-12,12),(u/su).clamp(-12,12),pilot.odds(x)[0])
        pred=head(z)*sy
        preds.append(th.stack((pred[...,0],u[...,2]+pred[...,1]),-1))
        x=roll.advance(x,u,pred)
    return th.stack(preds,1)

def label(batch,idx):
    x,u,y,r=batch
    return x[idx[:,0]],u[idx][...,1],th.stack((y[idx][...,0],u[idx][...,2]+y[idx][...,1]),-1)

@th.inference_mode()
def evaluate(net,head,test,idx,scale):
    x,d,y=label(test,idx)
    z=unroll(net,head,x,d,scale)
    check(th.isfinite(z).all().item(),"finite trajectory")
    check(th.allclose(unroll(net,head,x,d[:,:4],scale),z[:,:4],rtol=1.e-5,atol=1.e-7),"prefix invariance")
    record=test[-1][idx[:,0]]
    rows=[]
    for h in (1,4,8,16):
        err=(z[:,:h]-y[:,:h]).abs().mean((1,2))
        under=y[:,:h,...,1].abs().amax((1,2))-z[:,:h,...,1].abs().amax((1,2))
        units=th.stack((err[:,0]*1000,err[:,1],under.abs(),under.clamp_min(0)),1)
        rows.append(th.stack([units[record==i].mean(0) for i in range(12)]))
    return th.stack(rows).cpu().numpy().astype(float)

def name(variant,s,arm,n):return DEST/f"{variant}_{s}_{arm}_{n}.pt"

def train(variant,seed,lane,n,small=False):
    verify();th.set_num_threads(1);th.cuda.set_per_process_memory_fraction(.23)
    check(seed in SEEDS and n in BUDGET and variant in ("signed","plain"),"run")
    trainset=pilot.sample("H_train");test=pilot.sample("H_validation")
    fam=np.load(DATA/"families_train.npz")["family"]
    fit,ids=pilot.choose(trainset[-1],fam,n,seed)
    scale=pilot.scales(trainset,fit)
    st=starts("train")
    st=st[th.isin(trainset[-1][st],th.tensor(ids,device="cuda"))]
    val=th.tensor(roll.select(),device="cuda")
    check((trainset[-1][st]==trainset[-1][st+3]).all().item(),"fit boundary")
    for arm in ARMS[lane]:
        path=name(variant,seed,arm,n)
        weights,identity=source(variant,seed,arm,small)
        sig=dict(structure=variant,seed=seed,arm=arm,records=ids.tolist(),step=NSTEP,
             code=signature(),init=identity,targets=[sha(DATA/(p+".npz")) for p in ("H_train","H_validation","families_train")])
        if path.exists() and not small:
            check(th.load(path,map_location="cpu",weights_only=True)["sig"]==sig,"stale model")
            continue
        pilot.seed_all(seed+301);net=Shared(variant).cuda();net.load_state_dict(weights)
        net.requires_grad_(False)
        head=Head(6).cuda()
        opt=th.optim.AdamW(head.parameters(),lr=.0006,weight_decay=.01,fused=True)
        rng=th.Generator(device="cuda").manual_seed(seed+401)
        resume=path.with_suffix(".resume")
        first=0
        if resume.exists() and not small:
            state=th.load(resume,map_location="cpu",weights_only=True)
            check(state["sig"]==sig,"checkpoint")
            first=state["step"];head.load_state_dict(state["head"]);opt.load_state_dict(state["opt"]);rng.set_state(state["rng"])
        for k in range(first,3 if small else NSTEP):
            ix=st[th.randint(len(st),(32 if small else BATCH,),generator=rng,device="cuda")]
            x,d,y=label(trainset,ix[:,None]+th.arange(4,device="cuda"))
            with th.autocast("cuda",dtype=th.bfloat16):
                z=unroll(net,head,x,d,scale)
            diff=(z-y)/scale[2]
            loss=F.smooth_l1_loss(diff,th.zeros_like(diff),beta=.4)
            opt.zero_grad(set_to_none=True);loss.backward()
            th.nn.utils.clip_grad_norm_(head.parameters(),1.,error_if_nonfinite=True)
            opt.step()
            if (k+1)%80==0 and not small:
                tmp=path.with_suffix(".tmp")
                th.save(dict(sig=sig,head=pilot.cpu_state(head),opt=opt.state_dict(),step=k+1,rng=rng.get_state()),tmp)
                tmp.replace(resume)
                print(variant,seed,arm,n,k+1,float(loss),flush=True)
        check(all(th.equal(t.cpu(),weights[i]) for i,t in net.state_dict().items()),"frozen")
        vals=evaluate(net.eval(),head.eval(),test,val,scale)
        check(np.isfinite(vals).all(),"nonfinite")
        if not small:
            tmp=path.with_suffix(".part")
            th.save(dict(sig=sig,head=pilot.cpu_state(head),values=vals.tolist(),cuts=len(st)),tmp)
            tmp.replace(path)
        print("OK",variant,seed,arm,n,len(st),vals[-1].mean(0),flush=True)

def score(n):
    verify()
    means={};reports={};by={};records={};counts={};hashes={}
    for variant,arm in product(("signed","plain"),ARMS["clean"]+ARMS["withK"]):
        scores=[]
        for s in SEEDS:
            f=name(variant,s,arm,n);a=th.load(f,weights_only=True,map_location="cpu")
            g=a["sig"];key=f.stem
            check(g["code"]==signature() and g["seed"]==s and g["arm"]==arm and g["structure"]==variant,"paired models")
            check(g["targets"]==[sha(DATA/(p+".npz")) for p in ("H_train","H_validation","families_train")],"H digest")
            check(g["init"]["base"]==sha(RUN/"models"/f"{variant}_{s}_{dict(T5='P',T6='Kplus',Ktime='root')[arm] if arm!='T5-X' else 'PX'}.pt"),"initial state")
            check(len(g["records"])==n*12 and records.setdefault(s,g["records"])==g["records"],"paired target budget")
            check(counts.setdefault(s,a["cuts"])==a["cuts"],"cut count")
            hashes[key]=sha(f)
            scores.append(a["values"])
        v=np.asarray(scores)
        check(v.shape==(3,4,12,4) and np.isfinite(v).all(),"replay")
        by[variant+"_"+arm]=v
        means[variant+"_"+arm]=v.mean((0,2)).tolist()
    write(DEST/f"manifest_{n}.json",hashes)
    draws=np.random.default_rng(362812).integers(0,12,(10000,12))
    def compare(delta):
        x=delta.mean(0)
        y=x[:,draws,:].mean(2)
        return dict(gain=x.mean(1).tolist(),lo=np.quantile(y,.025,axis=1).tolist(),hi=np.quantile(y,.975,axis=1).tolist(),
          wins=(x>0).sum(1).tolist(),seed16=delta[:,-1].mean(1).tolist())
    for v in ("plain","signed"):
        for ref in ("T5","T5-X","Ktime"):
            reports[v+"_"+ref]=compare(by[v+"_"+ref]-by[v+"_T6"])
    reports["interaction"]=compare(by["signed_T5"]-by["signed_T6"]-by["plain_T5"]+by["plain_T6"])
    report("long"+str(n),records_per_family=n,models=len(hashes),valid_files=12,steps=[1,4,8,16],train_cuts=list(counts.values()),
           means=means,paired=reports,columns=["mrad","current_A","peak_mae_A","peak_under_A"])

if __name__=="__main__":
    if sys.argv[1]=="score":score(int(sys.argv[2]))
    else:train(sys.argv[1],int(sys.argv[2]),sys.argv[3],int(sys.argv[4]),"smoke" in sys.argv)
