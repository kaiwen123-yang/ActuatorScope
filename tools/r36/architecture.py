"""Is the benefit from self-attention? Paired token MLP and causal GRU controls for the same gate."""
from common import *
import torch as t
from torch import nn
import coupled as c,reliability as r, fresh
from itertools import product
import sys

ROOT=RUN/"er/control"
ROOT.mkdir(exist_ok=True,parents=True)
KINDS=("mlp","gru")
MODES=("ordinary","weighted")

class Point(nn.Module):
    def __init__(self):
        super().__init__()
        self.fn=nn.Sequential(nn.LayerNorm(64),nn.Linear(64,256),nn.SiLU(),nn.Linear(256,64))
    def forward(self,x):return x+self.fn(x)

class Recurrent(nn.Module):
    def __init__(self):
        super().__init__()
        self.seq=nn.GRU(64,64,4,batch_first=True)
        self.norm=nn.LayerNorm(64)
    def forward(self,x):return self.norm(self.seq(x)[0])

def make(kind,mode):
    net=r.PortGate(mode)
    check(kind in KINDS and mode in MODES,"variant")
    net.trunk=nn.Sequential(Point(),Point(),Point(),nn.LayerNorm(64)) if kind=="mlp" else Recurrent()
    return net.cuda()

def sig():return [sha(Path(__file__)),*fresh.stamp().tolist()]

@t.inference_mode()
def assess(net,scales,tag):
    data=fresh.load(tag)
    rows={}
    true=c.m.outcome(data["y"],data["plan"][:,0])
    for v in fresh.TAGS:
        token,e,_=r.feature(data["p"],data["hist"],data[v],data["base"],data["J"])
        x=((token.float()-scales[0])/scales[1]).clamp(-10,10)
        d,w=zip(*[net(k,l,h,True) for k,l,h in zip(x.split(512),data["J"].float().split(512),e.float().split(512))])
        first=t.cat(d).double()
        weight=t.cat(w).double() if net.mode=="weighted" else t.ones_like(e)
        last=fresh.iterate(data["p"],data["hist"],data[v],first,weight)
        for n,params in ((1,first),(3,last)):
            z,_=c.m.branch(data["p"],params,data["hist"],data["plan"])
            pred=c.m.outcome(z,data["plan"][:,0])
            result=c.m.evaluate(z,data["y"],pred,true,params,data["latent"])
            check(t.isfinite(result).all().item(),"scores")
            rows[f"{tag}_{v}_{n}"]=result.cpu().numpy()
    return rows

def fit(kind,s,smoke=False):
    c.setup(s)
    a,scales=r.fetch("fit","fit")
    args=[a[k] for k in ("x","J","e","p","hist","plan","y","target")]
    code=sig()
    for mode in MODES:
        path=ROOT/f"{kind}_{s}_{mode}.pt"
        receipt=path.with_suffix(".json")
        key=dict(kind=kind,mode=mode,seed=s,code=code)
        if receipt.exists() and not smoke:
            doc=json.loads(receipt.read_text())
            check(doc["sig"]==key and doc["rows"]==sha(path.with_suffix(".npz")) and doc["weight"]==sha(path),"run")
            continue
        c.setup(s)
        net=make(kind,mode)
        opt=t.optim.AdamW(net.parameters(),lr=.00065,weight_decay=.01,fused=True)
        draws=t.randint(len(a["p"]),(c.STEPS,c.BATCH),generator=t.Generator(device="cuda").manual_seed(s+910),device="cuda")
        first=0
        resume=path.with_suffix(".resume")
        if not smoke and resume.exists():
            ck=t.load(resume,map_location="cuda",weights_only=True)
            check(ck["sig"]==key,"resume")
            net.load_state_dict(ck["model"]);opt.load_state_dict(ck["opt"]);first=ck["step"]
        for j in range(first,4 if smoke else c.STEPS):
            opt.zero_grad(set_to_none=True)
            loss=c.objective(net,*(b[draws[j]] for b in args))
            loss.backward()
            norm=nn.utils.clip_grad_norm_(net.parameters(),1.)
            opt.step()
            if (j+1)%96==0:
                check(t.isfinite(norm).item() and t.isfinite(loss).item(),"finite")
                c.persist(resume,dict(sig=key,model=net.state_dict(),opt=opt.state_dict(),step=j+1))
                print(kind,s,mode,j+1,float(loss.detach()),flush=True)
        if smoke:
            print("smoke",kind,mode,sum(p.numel() for p in net.parameters()),float(loss.detach()))
            continue
        net.eval()
        rows={}
        for tag in fresh.PAIRS:rows.update(assess(net,scales,tag))
        c.persist(path,dict(sig=key,model=net.state_dict(),scale=scales))
        save(path.with_suffix(".npz"),**rows)
        write(receipt,dict(sig=key,rows=sha(path.with_suffix(".npz")),weight=sha(path),count=sum(p.numel() for p in net.parameters())))

def score():
    code=sig();rows={};counts={}
    for kind,mode,s in product(KINDS,MODES,SEEDS):
        path=ROOT/f"{kind}_{s}_{mode}.pt"
        rec=json.loads(path.with_suffix(".json").read_text())
        check(rec["sig"]==dict(kind=kind,mode=mode,seed=s,code=code) and rec["weight"]==sha(path) and rec["rows"]==sha(path.with_suffix(".npz")),"lineage")
        counts[kind]=rec["count"]
        with np.load(path.with_suffix(".npz")) as a:
            for k in a.files:rows.setdefault(k,{}).setdefault(kind+"_"+mode,[]).append(a[k])
    results={}
    for tag,variant,n in product(fresh.PAIRS,fresh.TAGS,(1,3)):
        key=f"{tag}_{variant}_{n}"
        x={k:np.stack(v) for k,v in rows[key].items()}
        with np.load(fresh.ROOT/f"rows_{tag}_{variant}.npz") as ref:
            check(np.array_equal(ref["sig"],np.array(code[1:])),"original scores")
            for mode in MODES:x["transformer_"+mode]=ref[mode+str(n)]
        check(all(v.shape==(3,4096,13) for v in x.values()),"shape")
        pairs={k+"_weight":c.compare(x[k+"_weighted"],x[k+"_ordinary"]) for k in (*KINDS,"transformer")}
        for k in KINDS:pairs["B_over_"+k]=c.compare(x["transformer_weighted"],x[k+"_weighted"])
        results[key]=dict(means={k:c.m.summarize(v) for k,v in x.items()},pairs=pairs)
    counts["transformer"]=sum(p.numel() for p in r.PortGate("weighted").parameters())
    report("e11",results=results,parameters=counts,columns=c.m.COLUMNS,models=12)
if __name__=="__main__":
    verify()
    if sys.argv[1]=="score":score()
    else:fit(sys.argv[1],int(sys.argv[2]),"smoke" in sys.argv)
