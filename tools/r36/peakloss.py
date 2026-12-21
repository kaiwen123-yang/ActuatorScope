"""D11. A matched four-step, axis-balanced peak auxiliary objective. H development replay only."""
from itertools import product
import sys
import torch as t
from torch.nn import functional as F
import pilot, roll, longrun as lr, decorrelate as dc
from evidence import CI
from common import *

DEST=RUN/"dr/d11"
DEST.mkdir(parents=True,exist_ok=True)
ARMS=("T5","T6","rotate")
SIZES=(8,1,4,2)

def objectives(z,y,sy):
    def huber(a):
        return F.smooth_l1_loss(a,t.zeros_like(a),beta=.4)
    traj=huber((z-y)/sy)
    a=z[...,1].abs().amax(1)
    b=y[...,1].abs().amax(1)
    # Each joint has its own scale, derived entirely from the fitting set.
    return traj+.25*huber((a-b)/sy[:,1])+.125*huber((a.amax(1)-b.amax(1))/sy[:,1].mean())

def path(m,s,arm,n):
    return DEST/f"{m}_{s}_{arm}_{n}.pt"

def store(file,data):
    tmp=file.with_suffix(".part")
    t.save(data,tmp)
    tmp.replace(file)

def source(m,s,arm):
    return (dc.swapped if arm=="rotate" else lr.source)(m,s,arm,False)

def sig(m,s,arm,n,ids,init):
    return dict(structure=m,seed=s,arm=arm,n=n,records=ids,init=init,
                step=lr.NSTEP,batch=lr.BATCH,code={**dc.sig(),"aux":sha(Path(__file__))},
                targets=[sha(DATA/(p+".npz")) for p in ("H_train","H_validation","families_train")])

def train(m,s,smoke):
    verify()
    t.set_num_threads(1)
    t.cuda.set_per_process_memory_fraction(.14)
    check(m in ("plain","signed") and s in SEEDS,"job")
    train=pilot.sample("H_train")
    test=pilot.sample("H_validation")
    fam=np.load(DATA/"families_train.npz")["family"]
    cuts=lr.starts("train")
    va=t.tensor(roll.select(),device="cuda")
    check(len(va)==367 and (train[-1][cuts]==train[-1][cuts+3]).all().item(),"records")
    for n in SIZES:
        fit,ids=pilot.choose(train[-1],fam,n,s)
        scale=pilot.scales(train,fit)
        st=cuts[t.isin(train[-1][cuts],t.tensor(ids,device="cuda"))]
        for arm in ARMS:
            weights,init=source(m,s,arm)
            key=sig(m,s,arm,n,ids.tolist(),init)
            previous,split=dc.get(m,s,arm,n)
            check(split==[key["records"],key["targets"],len(st)],"paired")
            f=path(m,s,arm,n)
            if f.exists() and not smoke:
                check(t.load(f,map_location="cpu",weights_only=True)["sig"]==key,"stale")
                continue
            pilot.seed_all(s+301)
            net=pilot.Shared(m).cuda()
            net.load_state_dict(weights)
            net.requires_grad_(False)
            head=pilot.Head(6).cuda()
            opt=t.optim.AdamW(head.parameters(),lr=.0006,weight_decay=.01,fused=True)
            rng=t.Generator(device="cuda").manual_seed(s+401)
            resume=f.with_suffix(".resume")
            first=0
            if resume.exists() and not smoke:
                ck=t.load(resume,map_location="cpu",weights_only=True)
                check(ck["sig"]==key,"resume")
                first=ck["step"]
                head.load_state_dict(ck["head"])
                opt.load_state_dict(ck["opt"])
                rng.set_state(ck["rng"])
            for k in range(first,3 if smoke else lr.NSTEP):
                ix=st[t.randint(len(st),(lr.BATCH,),generator=rng,device="cuda")]
                x,d,y=lr.label(train,ix[:,None]+t.arange(4,device="cuda"))
                with t.autocast("cuda",dtype=t.bfloat16):
                    z=lr.unroll(net,head,x,d,scale)
                loss=objectives(z,y,scale[2])
                opt.zero_grad(set_to_none=True)
                loss.backward()
                t.nn.utils.clip_grad_norm_(head.parameters(),1.,error_if_nonfinite=True)
                opt.step()
                if (k+1)%80==0 and not smoke:
                    store(resume,dict(sig=key,step=k+1,head=pilot.cpu_state(head),opt=opt.state_dict(),rng=rng.get_state()))
                    print("step",m,s,n,arm,k+1,float(loss.detach()),flush=True)
            check(all(t.equal(v.cpu(),weights[i]) for i,v in net.state_dict().items()),"trunk")
            v=lr.evaluate(net.eval(),head.eval(),test,va,scale)
            if smoke:
                print("smoke",m,s,v.shape)
                return
            store(f,dict(sig=key,cuts=len(st),head=pilot.cpu_state(head),values=v.tolist()))
            print("done",m,s,n,arm,v[-1].mean(0),flush=True)

def score():
    verify()
    groups={}
    for n in SIZES:
        values={}
        by_seed={}
        comparisons={}
        for m,a in product(("plain","signed"),ARMS):
            before=[]
            after=[]
            for s in SEEDS:
                orig,split=dc.get(m,s,a,n)
                obj=t.load(path(m,s,a,n),map_location="cpu",weights_only=True)
                check(obj["sig"]==sig(m,s,a,n,split[0],source(m,s,a)[1]),"lineage")
                check(split==by_seed.setdefault(s,split) and obj["cuts"]==split[2],"pair")
                before.append(orig)
                after.append(obj["values"])
            k=m+"_"+a
            for suffix,rows in (("_orig",before),("",after)):
                arr=np.array(rows)*[1,1000,1000,1000]
                check(arr.shape==(3,4,12,4) and np.isfinite(arr).all(),"numeric")
                values[k+suffix]=arr
            comparisons[k+"_loss"]=CI((values[k+"_orig"]-values[k])[:,-1])
        for m in ("signed","plain"):
            for a in ("T5","rotate"):
                comparisons[m+"_over_"+a]=CI((values[m+"_"+a]-values[m+"_T6"])[:,-1])
        for a in ARMS:
            comparisons["signed_over_plain_"+a]=CI((values["plain_"+a]-values["signed_"+a])[:,-1])
        comparisons["interaction"]=CI((values["signed_T5"]-values["signed_T6"]-values["plain_T5"]+values["plain_T6"])[:,-1])
        groups[str(12*n)]={"means":{k:v.mean((0,2)).tolist() for k,v in values.items()},"paired":comparisons}
    report("d11",models=72,files=12,blocks=367,groups=groups,horizons=[1,4,8,16],
           units=["mrad","mA","peak_mA","under_mA"])

if __name__=="__main__":
    if sys.argv[1]=="score":score()
    else:train(sys.argv[1],int(sys.argv[2]),"smoke" in sys.argv)
