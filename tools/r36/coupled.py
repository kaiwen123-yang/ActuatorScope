"""AS-R36E4. Train through both ports. Fixed history-only virtual probes and a retained ordinary readout."""
from common import *
import mechanics as m
import plantdata as pd
import observer as ob
import torch as t
from torch import nn
from torch.nn import functional as F
import sys

ROOT=RUN/"er/fit"
ROOT.mkdir(exist_ok=True,parents=True)
MAIN=("plain","signed","random","reverse","drive","shaft","absolute")
ANCHOR=("refine_plain","refine_signed","refine_random","refine_reverse")
VALID=("nominal","load","stress")
STEPS=384
BATCH=384
WIDTH=64

def readweights(ordinary,msg,mode):
    if mode=="plain" or mode=="random":return ordinary
    if mode=="reverse":msg=msg.flip(1)
    if mode=="absolute":msg=msg.abs()
    signal=msg-msg.mean(1,keepdim=True)
    return ordinary+signal/(.1+signal.abs().sum(1,keepdim=True))

class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.map=nn.Sequential(nn.LayerNorm(WIDTH),nn.Linear(WIDTH,3*WIDTH))
        self.proj=nn.Linear(WIDTH,WIDTH)
        self.ff=nn.Sequential(nn.LayerNorm(WIDTH),nn.Linear(WIDTH,2*WIDTH),nn.SiLU(),nn.Linear(2*WIDTH,WIDTH))

    def forward(self,h):
        n,k,w=h.shape
        q,a,b=self.map(h).view(n,k,3,4,w//4).permute(2,0,3,1,4).unbind(0)
        h=h+self.proj(F.scaled_dot_product_attention(q,a,b,is_causal=True).transpose(1,2).reshape(n,k,w))
        return h+self.ff(h)

class Encoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.input=nn.Linear(28,WIDTH)
        self.time=nn.Parameter(t.randn(pd.H,WIDTH)*.01)
        self.blocks=nn.Sequential(Block(),Block(),Block(),nn.LayerNorm(WIDTH))
        self.attention=nn.Linear(WIDTH,3)
    def forward(self,token,msg,mode):
        h=self.blocks(self.input(token)+self.time)
        w=readweights(self.attention(h).softmax(1),msg,mode)
        reads=(w.transpose(1,2)@h).flatten(1)
        return t.cat([h[:,-1],h.mean(1),reads],1)

class Coupled(nn.Module):
    def __init__(self,variant):
        super().__init__()
        check(variant in MAIN+ANCHOR,"mode")
        self.mode=variant.removeprefix("refine_")
        self.anchor=variant in ANCHOR
        self.encoder=Encoder()
        if self.mode=="random":self.encoder.requires_grad_(False)
        self.head=nn.Sequential(nn.LayerNorm(WIDTH*5),nn.Linear(WIDTH*5,96),nn.SiLU(),nn.Linear(96,2))
        self.register_buffer("active",t.tensor([float(self.mode!="shaft"),float(self.mode!="drive")]))
        self.register_buffer("bounds",t.tensor(ob.BOUND,dtype=t.float32))
        # Start at the nominal plant, or at the same one-step estimate for anchored variants.
        nn.init.zeros_(self.head[-1].weight);nn.init.zeros_(self.head[-1].bias)
    def forward(self,token,msg,first):
        z=self.encoder(token,msg,self.mode)
        correction=self.head(z)
        if self.anchor:
            return (first+self.bounds*.35*t.tanh(correction)).clamp(-self.bounds,self.bounds)
        return self.active*self.bounds*t.tanh(correction)

def prepare(tag,scale=None):
    a=m.data(tag)
    feature=t.cat([a["tokens"],a["p"][:,None,:].expand(-1,pd.H,-1)],2)
    if scale is None:
        check(tag=="fit","training scale")
        scale=(feature.mean((0,1)),feature.std((0,1)).clamp_min(1e-5))
    a["features"]=((feature-scale[0])/scale[1]).clamp(-8,8)
    a["target"]=m.outcome(a["y"],a["plan"][:,0])
    return a,scale

def objective(net,token,msg,first,p,hist,plan,y,target):
    # Three dynamic outputs and two finite intervention differences. No latent parameter label.
    coeff=net(token,msg,first)
    z,_=m.branch(p,coeff,hist,plan)
    out=m.outcome(z,plan[:,0])
    e=(z-y)/z.new_tensor([.003,.20,.10])
    peak=(out-target)/z.new_tensor([3.,.18,.12])
    effect=m.effects(m.price(out))-m.effects(m.price(target))
    def huber(a):return F.smooth_l1_loss(a,t.zeros_like(a),beta=.4)
    return .4*huber(e)+.3*huber(peak)+.3*huber(effect/.4)

def setup(s):
    check(s in SEEDS,"seed")
    t.set_num_threads(1);t.cuda.set_per_process_memory_fraction(.18)
    t.backends.cuda.matmul.allow_tf32=False
    t.manual_seed(s)
    np.random.seed(s)

def fingerprint():
    return [sha(Path(k)) for k in (__file__,m.__file__,pd.__file__,ob.__file__,OUT/"e2.json",OUT/"e3.json")]

@t.inference_mode()
def evaluate(net,a):
    pred=[]
    for i in range(0,len(a["p"]),512):
        sl=slice(i,i+512)
        corr=net(a["features"][sl],a["message"][sl],a["gn1"][sl])
        z,_=m.branch(a["p"][sl],corr,a["hist"][sl],a["plan"][sl])
        out=m.outcome(z,a["plan"][sl,0])
        pred.append(m.evaluate(z,a["y"][sl],out,a["target"][sl],corr,a["latent"][sl]))
    return t.cat(pred).cpu().numpy().astype(float)

def persist(f,obj):
    tmp=f.with_suffix(".part");t.save(obj,tmp);tmp.replace(f)

def fit(s,variants,smoke=False):
    verify();setup(s)
    a,scale=prepare("fit")
    valid={k:prepare(k,scale)[0] for k in VALID}
    inputs=[a[k] for k in ("features","message","gn1","p","hist","plan","y","target")]
    code=fingerprint()
    for variant in variants:
        key=ROOT/f"{variant}_{s}"
        receipt=key.with_suffix(".json");f=key.with_suffix(".pt");resume=key.with_suffix(".resume")
        signature=dict(variant=variant,seed=s,steps=STEPS,batch=BATCH,code=code)
        if receipt.exists() and not smoke:
            r=json.loads(receipt.read_text())
            check(r["signature"]==signature and r["weights"]==sha(f) and r["rows"]==sha(key.with_suffix(".npz")),"cache")
            continue
        setup(s)
        net=Coupled(variant).cuda()
        opt=t.optim.AdamW([p for p in net.parameters() if p.requires_grad],lr=.00065,weight_decay=.01,fused=True)
        # Same ordered minibatches in every arm. No dropout. Restart from the exact next batch.
        gen=t.Generator(device="cuda").manual_seed(s+910)
        draws=t.randint(len(a["p"]),(STEPS,BATCH),generator=gen,device="cuda")
        start=0
        if not smoke and resume.exists():
            obj=t.load(resume,map_location="cuda",weights_only=True)
            check(obj["sig"]==signature,"restart")
            start=obj["step"];net.load_state_dict(obj["net"]);opt.load_state_dict(obj["opt"])
        begin=time.monotonic()
        for j in range(start,6 if smoke else STEPS):
            opt.zero_grad(set_to_none=True)
            loss=objective(net,*(z[draws[j]] for z in inputs))
            loss.backward()
            norm=nn.utils.clip_grad_norm_(net.parameters(),1.)
            opt.step()
            if (j+1)%96==0 or (smoke and j==5):
                check(t.isfinite(loss).item() and t.isfinite(norm).item(),"training")
                if not smoke:
                    persist(resume,dict(net=net.state_dict(),opt=opt.state_dict(),step=j+1,sig=signature))
                print(variant,s,j+1,"loss",float(loss.detach()),"time",time.monotonic()-begin,flush=True)
        net.eval()
        results={k:evaluate(net,v) for k,v in valid.items()}
        check(all(z.shape==(2048,len(m.COLUMNS)) and np.isfinite(z).all() for z in results.values()),"scores")
        if smoke:
            print("smoke","MiB",t.cuda.max_memory_allocated()//2**20,flush=True)
            continue
        persist(f,dict(net=net.state_dict(),sig=signature,scale=scale))
        save(key.with_suffix(".npz"),**results)
        write(receipt,dict(signature=signature,weights=sha(f),rows=sha(key.with_suffix(".npz"))))
        print("done",variant,s,[round(z[:,0].mean(),7) for z in results.values()],flush=True)

def compare(a,b):
    # Positive means a has smaller error. Resample whole parents after averaging initializations.
    diff=b-a
    u=diff.mean(0)
    rng=np.random.default_rng(366211)
    ci=np.quantile(np.concatenate([u[rng.integers(len(u),size=(128,len(u))),0].mean(1) for j in range(32)]),[.025,.975])
    return dict(gain=u.mean(0).tolist(),ci_regret=ci.tolist(),wins=int((u[:,0]>1e-8).sum()),
                losses=int((u[:,0]<-1e-8).sum()),seed_gains=diff[:,:,0].mean(1).tolist())

def score(variants,name):
    verify()
    code=fingerprint()
    output={}
    for tag in VALID:
        x={}
        with np.load(ob.BANK/f"est_{tag}.npz") as bank:
            check(bank["code"].item()==sha(Path(m.__file__)),"estimator lineage")
            for v in ("zero","gn1","gn3","hidden"):x[v]=np.repeat(bank[v][None],3,0)
        for v in variants:
            rows=[]
            for s in SEEDS:
                f=ROOT/f"{v}_{s}.json";r=json.loads(f.read_text())
                check(r["signature"]==dict(variant=v,seed=s,steps=STEPS,batch=BATCH,code=code)
                      and r["weights"]==sha(f.with_suffix(".pt")) and r["rows"]==sha(f.with_suffix(".npz")),"receipt")
                with np.load(f.with_suffix(".npz")) as a:rows.append(a[tag])
            x[v]=np.stack(rows)
        target="refine_signed" if "refine_signed" in x else "signed"
        output[tag]=dict(table={k:m.summarize(z) for k,z in x.items()},
                         pairs={target+"_over_"+k:compare(x[target],z) for k,z in x.items() if k!=target})
    report(name,results=output,columns=m.COLUMNS,variants=list(variants),seeds=SEEDS,steps=STEPS,batch=BATCH)

if __name__=="__main__":
    if sys.argv[1]=="score":
        score(MAIN,"e4") if len(sys.argv)==2 else score(MAIN+ANCHOR,"e5")
    else:
        modes=MAIN if len(sys.argv)==2 else ANCHOR if sys.argv[2]=="anchor" else (sys.argv[2],)
        fit(int(sys.argv[1]),modes,"smoke" in sys.argv)
