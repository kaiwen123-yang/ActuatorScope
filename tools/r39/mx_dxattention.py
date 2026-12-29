"""Replace only the GRU memory with a causal attention stack close in parameter count."""
from dx_altfit import *
ATTN_K=("plain","filter","gate_features")
class AttentionBlock(nn.Module):
    def __init__(self):
        super().__init__()
        self.norm=nn.LayerNorm(64)
        self.qkv=nn.Linear(64,192)
        self.mix=nn.Linear(64,64)
        self.ff=nn.Sequential(nn.LayerNorm(64),nn.Linear(64,112),nn.SiLU(),nn.Linear(112,64))
        angle=torch.arange(LC,dtype=torch.float32)[:,None]*10000.**(-torch.arange(8,dtype=torch.float32)/8.)
        self.register_buffer("cs",torch.cos(angle))
        self.register_buffer("sn",torch.sin(angle))
    def rotate(self,x):
        a=x[...,0::2];b=x[...,1::2]
        c=self.cs[:x.shape[2]];s=self.sn[:x.shape[2]]
        return torch.stack([a*c-b*s,b*c+a*s],-1).flatten(-2)
    def forward(self,x):
        n,t,_=x.shape
        q,k,v=self.qkv(self.norm(x)).view(n,t,3,4,16).permute(2,0,3,1,4).unbind(0)
        h=nn.functional.scaled_dot_product_attention(self.rotate(q),self.rotate(k),v,is_causal=True)
        x=x+self.mix(h.transpose(1,2).reshape(n,t,64))
        return x+self.ff(x)

class CausalHistory(nn.Module):
    def __init__(self):
        super().__init__()
        self.path=nn.Sequential(nn.Linear(H_D,64),AttentionBlock(),AttentionBlock(),nn.LayerNorm(64),nn.Linear(64,H_D))
    def forward(self,x,h=None):
        seq=x if h is None else torch.cat((h,x),1)
        assert seq.size(1)<=LC
        return self.path(seq)[:,-x.size(1):],seq
class AttentionControl(Duo):
    def __init__(self,k):
        super().__init__(k)
        self.memory=CausalHistory()

def check():
    setup(41310)
    data,t,_=load_duet("train",batch_count=1)
    gap=[];params=[]
    for k in ATTN_K:
        model=AttentionControl(k)
        params.append(sum(p.numel()for p in model.parameters()))
        *_,e=emit_batch(model,data)
        gap.append(e)
        f=flatten_data(tens(data,"cpu"))
        with torch.no_grad():
            base=model(f);h=None
            for n in range(LEN_D):
                v=model({tag:a[:4,n:n+1]for tag,a in f.items()},h)
                h=v[-1]
                for j in range(3):gap.append(float((v[j][:,0]-base[j][:4,n]).abs().max()))
    assert max(gap)<1.e-4
    result(dict(max_initial=max(gap),count=params[0],reference=sum(v.numel()for v in Duo("plain").parameters())))

def predict_attention(k,out):
    setup(PSEED[0])
    x,_,_=load_duet("test","features")
    gaps=[]
    for seed in PSEED:
        net=model_at(k,dep(f"{k}_{seed}"),AttentionControl)
        s,t,q,gap=emit_batch(net,x)
        assert np.isfinite(s).all()and np.isfinite(q).all()and np.isfinite(t).all()
        gaps.append(gap)
        save(out/f"s{seed}.npz",state=s,theta=t,branch=q)
    result(dict(name=k,prefix_gap=max(gaps),parents=len(s)))

def analysis_attention(out):
    x,t,tags=load_duet("test")
    scores={};seeds=[];gaps=[]
    with np.load(verify(DIR/"dxduoscore/summary")/"parents.npz")as f:
        for k in (*ATTN_K,"gate_linked","gate_free","ridge_split"):scores[k]=f[k]
    for kind in ATTN_K:
        name="attention_"+kind
        p=dep("infer_"+kind);metrics=[]
        gaps.append(json.loads((p/"result.json").read_text())["prefix_gap"])
        for seed in PSEED:
            with np.load(p/f"s{seed}.npz")as f:
                s,q,b=(f[k].astype(float)for k in ("state","branch","theta"))
            v=measure_d(s,q,b,t,tags,2.*x["act"][...,32])
            metrics.append(v)
            seeds.append(dict(method=name,seed=seed,n=len(v),**recorded_metrics(name,v.mean((0,1)))))
        scores[name]=np.mean(metrics,0)
    pairs=[("attention_"+k,k)for k in ATTN_K]+[("attention_gate_features","attention_plain"),
        ("attention_gate_features","attention_filter"),("gate_linked","attention_plain"),
        ("gate_linked","attention_gate_features"),("attention_plain","ridge_split")]
    table,tests=compare_models(scores,pairs)
    export(out/"models.csv",table);export(out/"contrasts.csv",tests);export(out/"seeds.csv",seeds)
    result(dict(seed=DATA_D["test"][0],n=len(x["x"]),methods=ATTN_K,seeds=PSEED,
        params=json.loads((dep("audit")/"result.json").read_text()),max_prefix=max(gaps),comparisons=len(tests),
        fits=[json.loads((dep(f"{k}_{s}")/"result.json").read_text())for k in ATTN_K for s in PSEED]))

def plan():
    verify_graph("dxduoscore",True)
    jobs={"audit":Task("mx_dxattention.py",("audit",),files=AFILES)}
    for s in PSEED:
        for k in ATTN_K:jobs[f"{k}_{s}"]=Task("mx_dxattention.py",("train",k,s),("audit",),gpu=5400)
    for k in ATTN_K:jobs["infer_"+k]=Task("mx_dxattention.py",("infer",k),tuple(f"{k}_{s}"for s in PSEED))
    jobs["summary"]=Task("mx_dxattention.py",("summary",),tuple(jobs))
    return jobs

if __name__=="__main__":
    op=sys.argv[1];out=Path(os.environ["MX_OUT"])
    if op=="audit":check()
    elif op=="train":train_alternative(AttentionControl,compute_sets,sys.argv[2],int(sys.argv[3]),out)
    elif op=="infer":predict_attention(sys.argv[2],out)
    else:analysis_attention(out)
