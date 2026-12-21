"""AS-R36E1. All five-way source transplants with fresh per-axis H readouts."""
from common import *
import simple, pilot, increment
from evidence import CI
import torch as t
from math import comb
from itertools import product
import sys

ROOT=RUN/"er/layers_strict"
ROOT.mkdir(exist_ok=True,parents=True)
GROUPS=("input","block1","block2","block3","read")
KINDS=("plain","signed")
SOURCES=("T6","rotate")
ARMS=("T5","T6","rotate","random")

def split_gain(errors):
    """errors[..., coalition, metric], return average added accuracy over all 120 orders."""
    check(errors.shape[-2]==32,"all coalitions required")
    marginal=[]
    for j in range(5):
        marginal.append(sum((errors[...,m,:]-errors[...,m|(1<<j),:])/(5*comb(4,m.bit_count()))
                            for m in range(32) if not (m>>j)&1))
    a=np.stack(marginal,axis=-2)
    np.testing.assert_allclose(a.sum(-2),errors[...,0,:]-errors[...,-1,:],atol=1e-9)
    return a

def base_data():
    return simple.groups()[:2],simple.load("train"),simple.load("validation"),pilot.sample("H_train")

def fold(data,j):
    (ft,fv),tr,va,frames=data
    train=ft[tr[-1]]!=j
    test=fv[va[-1]]==j
    x,u,y,ids=[np.concatenate([a[train],b[test]]) for a,b in zip(tr,va)]
    n=int(train.sum())
    check(len(np.unique(ids[:n]))==88 and len(np.unique(ids[n:]))==1,"fold")
    check((ft[ids[:n]]!=j).all() and (fv[ids[n:]]==j).all(),"family leakage")
    fit=t.tensor(np.flatnonzero(ft[frames[-1].cpu().numpy()]!=j),device="cuda")
    sx,su,_=pilot.scales(frames,fit)
    X=t.tensor(x,dtype=t.float32,device="cuda")
    U=t.tensor(np.stack([u+x[:,:,-1,1],u,x[:,:,-1,3],np.full_like(u,.05)],-1),dtype=t.float32,device="cuda")
    F=t.tensor(simple.make(x,u)["combined"],device="cuda")
    return (X/sx[:,None]).clamp(-12,12),(U/su).clamp(-12,12),pilot.odds(X)[0],F,t.tensor(y,device="cuda"),n

def metrics(raw,y,n,h=None):
    f=raw if h is None else t.cat([raw,h.double()],2)
    # Only the training prefix sets scale, centering and slope.
    z=((f-f[:n].mean(0))/f[:n].std(0).clamp_min(1e-6)).clamp(-4,4).transpose(0,1)
    a=z[:,:n]
    b=y[:n].T[:,:,None]
    m=b.mean(1,keepdim=True)
    g=a.transpose(1,2)@a
    g.diagonal(dim1=1,dim2=2).add_(.1*n)
    weight=t.linalg.solve_ex(g,a.transpose(1,2)@(b-m))
    hat=(z[:,n:]@weight.result+m).squeeze(-1).T.clamp_min(0)
    err=(hat-y[n:]).abs()
    other=[0,1,3,4,5]
    gap=y[n:].amax(1)-hat.amax(1)
    no3=y[n:,other].amax(1)-hat[:,other].amax(1)
    return t.cat([t.stack([err.mean(),gap.abs().mean(),no3.abs().mean(),gap.clamp_min(0).mean()]),
                  err.mean(0)])*1000,weight.info

def read(last,h,u,s):
    a=last.layers[3](h).reshape(len(u),6,12,pilot.WIDTH)
    mem=(a*(s.unsqueeze(-1) if last.variant=="signed" else 1./12)).sum(2)
    return last.act(t.cat([a[:,:,-1]+last.write(mem),u],-1))

def forward_all(lo,hi,X,U,s,raw,y,n):
    # Each path is one bit mask: a set bit chooses the donor for that group.
    states=[net.inp(X.flatten(0,1))+net.tpos for net in (lo,hi)]
    for j in range(3):
        states=[t.cat([net.layers[j](q) for q in a.split(8192)]) for net in (lo,hi) for a in states]
    table=[];flags=[]
    for net in (lo,hi):
        for h in states:
            z=read(net,h,U,s)
            v,ok=metrics(raw,y,n,z)
            table.append(v);flags.append(ok)
    check(not t.stack(flags).any().item(),"ridge factorization")
    out=t.stack(table).cpu().numpy()
    check(np.isfinite(out).all(),"finite cells")
    return out

def signature():
    return np.array([sha(Path(p)) for p in (__file__,pilot.__file__,increment.__file__,simple.__file__)]+
                    [sha(DATA/(k+".npz")) for k in ("H_train","H_validation","families_train","families_validation","K")])

@t.inference_mode()
def run(seed,smoke):
    verify()
    t.set_num_threads(1);t.cuda.set_per_process_memory_fraction(.23)
    check(seed in SEEDS,"seed")
    nets={(m,a):increment.frozen(m,seed,a).cuda() for m,a in product(KINDS,ARMS)}
    # Source initialization enables TF32. Match CPU D14 on extreme feature standardization.
    t.backends.cuda.matmul.allow_tf32=False
    data=base_data();sig=signature()
    for j in range(1 if smoke else 12):
        p=ROOT/f"{seed}_{j}.npz"
        if p.exists() and not smoke:
            check(np.array_equal(np.load(p)["sig"],sig),"stale fold")
            continue
        X,U,s,F,y,n=fold(data,j)
        out={}
        prev=np.load(RUN/"dr/d14"/f"{j}.npz")
        raw,info=metrics(F,y,n)
        check(not info.any().item(),"raw")
        out["explicit"]=raw.cpu().numpy()
        np.testing.assert_allclose(out["explicit"],prev["combined"][0],atol=1e-5)
        diffs=[]
        for m in KINDS:
            for src in SOURCES:
                rows=forward_all(nets[m,"T5"],nets[m,src],X,U,s,F,y,n)
                out[m+"_"+src]=rows
                for idx,arm in [(0,"T5"),(31,src)]:
                    diffs.append(abs(rows[idx]-prev[m+"_"+arm+"_combined"][SEEDS.index(seed)]).max())
            rand=nets[m,"random"]
            h=t.cat([rand(a,b,c) for a,b,c in zip(X.split(512),U.split(512),s.split(512))])
            v,info=metrics(F,y,n,h)
            check(not info.any().item(),"random")
            out[m+"_random"]=v.cpu().numpy()
            diffs.append(abs(out[m+"_random"]-prev[m+"_random_combined"][SEEDS.index(seed)]).max())
        print("fold",seed,j,n,len(y)-n,"max D14 diff mA",max(diffs),"MiB",t.cuda.max_memory_allocated()//2**20,flush=True)
        check(max(diffs)<.1,"D14 endpoints")
        if not smoke:save(p,**out,sig=sig,gap=np.array(max(diffs)),valid=np.array(len(y)-n))

def score():
    verify();sig=signature()
    cells=[[np.load(ROOT/f"{s}_{j}.npz") for j in range(12)] for s in SEEDS]
    check(all(np.array_equal(a["sig"],sig) for batch in cells for a in batch),"receipt")
    check(all(sum(int(x["valid"]) for x in batch)==367 for batch in cells),"H16")
    def get(key):return np.array([[a[key] for a in v] for v in cells])
    def ci(v):return CI(v[...,:4])
    stats={};all_means={};ends={}
    for m in KINDS:
        a,b=[get(m+"_"+v) for v in SOURCES]
        np.testing.assert_allclose(a[:,:,0],b[:,:,0],atol=1.e-7)
        u=split_gain(a);v=split_gain(b)
        rows={}
        for j,k in enumerate(GROUPS):
            bit=1<<j
            rows[k]=dict(credit=ci(u[:,:,j]),wrong=ci(v[:,:,j]),clock=ci(u[:,:,j]-v[:,:,j]),
                alone=ci(a[:,:,0]-a[:,:,bit]),withdraw=ci(a[:,:,31-bit]-a[:,:,31]),
                alone_clock=ci(b[:,:,bit]-a[:,:,bit]),by_joint=u[:,:,j,4:].mean((0,1)).tolist())
        rand=get(m+"_random")
        stats[m]=dict(layers=rows,gain=ci(a[:,:,0]-a[:,:,31]),over_random=ci(rand-a[:,:,31]),
           over_rotate=ci(b[:,:,31]-a[:,:,31]),over_explicit=ci(get("explicit")-a[:,:,31]))
        for k,f in (("T5",a[:,:,0]),("T6",a[:,:,31]),("rotate",b[:,:,31]),("random",rand)):
            ends[m+"_"+k]=f.mean((0,1)).tolist()
        for name,f in (("T6",a),("rotate",b)):all_means[m+"_"+name]=f.mean((0,1)).tolist()
    ends["explicit"]=get("explicit").mean((0,1)).tolist()
    report("e1",results=stats,endpoints=ends,masks=all_means,files=12,blocks=367,groups=list(GROUPS),
           max_D14_gap_mA=float(get("gap").max()),units="mA",columns=["avg_joint","all","no3","under"]+[f"J{i}" for i in range(1,7)])
if __name__=="__main__":
    if sys.argv[1]=="score":score()
    else:run(int(sys.argv[1]),"smoke" in sys.argv)
