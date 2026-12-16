"""Post-hoc controls. Share the signed residual but remove the geometric logit bias."""
import argparse
import json
import torch
import numpy as np
from pathlib import Path
from contextlib import contextmanager

import p12_learn as loop
from fork.p12_model import Router,build
from p11_family import ROOT,digest
from p11_dag import locked,record,now
from p12_gate import table
from p12_probe import arrays
from p12_evaluate import measure
from p12_identify import data as generate

OUT = ROOT/"local/p12/signed"
CONTROL = ("plain","uniform_read","gru","static")


class SignedControl(Router):
    def __init__(self,kind):
        assert kind in CONTROL
        super().__init__(kind)

    def forward(self,*args):
        _,members,w = super().forward(*args)
        signed = args[-1]
        # Same additive branch adjustment as the signed model. The anchor is
        # exactly zero before the shift. Ignore prior logits for every control.
        correction = self.strength.tanh()*signed.repeat_interleave(10,dim=-1)
        members = members+correction
        return (members*w[:,:,None,None]).sum(1),members,w


def prepare(raw,kind):
    d = build(raw,"signed")
    return (*d[:-2],torch.zeros_like(d[-2]),d[-1])


def sig():
    return dict(loop.signature(),extension=digest(Path(__file__)))


@contextmanager
def factories():
    # In this isolated worker only, retain the P12N optimizer, batch and
    # checkpoint protocol byte-for-byte. Do not change any upstream source.
    original = loop.Router,loop.build
    try:
        loop.Router,loop.build = SignedControl,prepare
        yield
    finally:
        loop.Router,loop.build = original


def worker(seed):
    datasets = [loop.data("train"),loop.data("validation")]
    x = prepare([a[:4] for a in datasets[1][0]],"plain")
    plain = SignedControl("plain").cuda()
    ref = Router("signed").cuda()
    ref.load_state_dict(plain.state_dict())
    with torch.no_grad():
        ref.strength.fill_(.5)
        plain.strength.fill_(.5)
        for a,b in zip(plain(*x),ref(*x)):
            torch.testing.assert_close(a,b,atol=.0002,rtol=2e-6)
    print("masked signed output verified",seed,flush=True)
    with factories():
        for kind in CONTROL:
            path = OUT/f"{kind}_{seed}"
            with locked(path):
                loop.train(kind,seed,datasets,sig(),path)
            torch.cuda.empty_cache()


def analytic(raw,alpha):
    d = prepare(raw,"plain")
    base = d[5]
    w = 1/(1+10*d[2])
    w = w/w.sum(1,keepdims=True)
    weights = w[:,:,None,None]
    phi = d[-1].repeat_interleave(10,dim=-1)
    if alpha is None:
        return (weights*base).sum(1), (weights*phi).sum(1)
    members = base+alpha*phi
    return (weights*members).sum(1),members,w


def fit():
    x,(y,_) = loop.data("train")
    b,p = analytic(x,None)
    err = y-b
    d = err[:,1:]-err[:,:1]
    adj = p[:,1:]-p[:,:1]
    # Fit just one bounded multiplier, no validation target or cost.
    return float(((d*adj).double().sum()/adj.double().square().sum().clamp_min(1e-12)).clamp(-1,1))


@torch.inference_mode()
def evaluate():
    alpha = fit()
    print("training-only multiplier",alpha,flush=True)
    config = sig()
    details = []
    for kind in CONTROL:
        for seed in loop.SEEDS:
            path = OUT/f"{kind}_{seed}"
            done = json.loads((path/"train.done").read_text())
            assert done["exit"]==0 and done["step"]==loop.STEPS
            check_training_version(done,config)
            assert all(digest(path/k)==sha for k,sha in done["hashes"].items())
            prev = json.loads((loop.RUN/f"signed_{seed}"/"train.done").read_text())
            assert prev["config"]["sample"]==done["config"]["sample"]
            ck = torch.load(path/"last.pt",map_location="cpu",weights_only=True)
            assert ck["config"]==done["config"]
            assert {int(s["step"]) for s in ck["opt"]["state"].values()}=={2560}
            details.append(dict(encoder=kind,seed=seed,steps=ck["step"],parameters=done["parameters"],
               signed_strength=ck["model"]["strength"].tanh().item(),analytic_strength=alpha,
               input_sha=done["config"]["sample"],weights_sha=done["hashes"]["last.pt"]))
    table("signed_jobs",details)
    comparisons,parents = [],[]
    for panel in ("P11","P12_0","P12_16","P12_24"):
        if panel=="P11":
            raw,(target,ref) = loop.data("validation")
            target = target.cpu().numpy().astype(float)
        else:
            lag = int(panel.split("_")[1])
            raw,ref = arrays(lag)
            target = np.concatenate([generate(np.arange(i,i+32),True)[1]["y"]
                                    for i in range(1024,1536,32)])*1000
        n = len(ref)//8
        goal = ref.cpu().numpy().astype(float)
        real = np.sqrt(((target-goal[:,None])**2).mean(-1))
        estimates = {}
        def append(k,y,j):
            estimates.setdefault(k,[]).append(measure(y.astype(float),j.astype(float),real,goal,target))
        for value,name in ((0.,"physics"),(alpha,"scalar")):
            y,m,w = analytic(raw,value)
            costs = loop.costs((y,m,w),ref,"plain")
            append(name,y.cpu().numpy(),costs.cpu().numpy())
        d = prepare(raw,"plain")+ (ref.new_empty(len(ref),0),ref)
        for kind in CONTROL:
            for seed in loop.SEEDS:
                net = SignedControl(kind).cuda().eval()
                ckpt = torch.load(OUT/f"{kind}_{seed}/last.pt",map_location="cpu",weights_only=True)
                net.load_state_dict(ckpt["model"])
                y,cost,_ = loop.predictions(net,d)
                append("signed_"+kind,y,cost)
        for kind in ("signed","aligned","plain","gru","static","uniform_read"):
            for seed in loop.SEEDS:
                path = (loop.RUN/f"{kind}_{seed}/final.npz" if panel=="P11" else
                        ROOT/f"local/p12/transfer/frozen/{lag}_{kind}_{seed}.npz")
                with np.load(path) as f:
                    append(kind,f["y"],f["j"])
        merged = {k:{c:np.mean([a[c].reshape(n,8).mean(1) for a in v],0)
                       for c in ("position","effect","regret","tracking")} for k,v in estimates.items()}
        draw = np.random.default_rng(111217).integers(n,size=(10000,n))
        freq = np.bincount((draw+n*np.arange(10000)[:,None]).ravel(),minlength=draw.size).reshape(draw.shape)/n
        for name in merged:
            for against in ("physics","signed","plain",name[7:] if name.startswith("signed_") else "scalar"):
                if name==against or any(a["panel"]==panel and a["method"]==name and a["reference"]==against for a in comparisons):
                    continue
                for k,x in merged[name].items():
                    delta = x-merged[against][k]
                    low,high = np.quantile(freq@delta,[.025,.975])
                    comparisons.append(dict(panel=panel,method=name,reference=against,metric=k,parents=n,
                       mean_mrad=x.mean(),control_mrad=merged[against][k].mean(),change=delta.mean(),lo=low,hi=high,
                       better=(delta<-1e-8).sum(),worse=(delta>1e-8).sum()))
        for i in range(n):
            parents.append(dict(panel=panel,parent=i+(512 if panel=="P11" else 1024),
                      **{m+"_"+k:v[i] for m,x in merged.items() for k,v in x.items() if k!="tracking"}))
        print(panel,"validated",len(parents),flush=True)
        del raw,d,ref
    table("signed_controls",comparisons)
    table("signed_control_parents",parents)


def check_training_version(done,expected):
    """The first evaluator read 'optimizer' instead of 'opt' after all jobs
    completed. Verify its full hash and identical training code separately.
    Keep the original receipts immutable, including their recorded version."""
    import hashlib
    old = "594ac671454bac7eab63bb9189f444f00ab77102fba844886b7e452a5214efbc"
    trained = done["config"]
    if trained["extension"]==old:
        body = Path(__file__).read_bytes().split(b"@torch.inference_mode()")[0]
        assert hashlib.sha256(body).hexdigest()=="b1120fbd7ce913ada807ec01deb4b73b4b8d16305948ad0950f53cf5334f7c94"
        assert all(trained[k]==v for k,v in expected.items() if k!="extension")
    else:
        assert all(trained[k]==v for k,v in expected.items())


def complete(seed):
    for kind in CONTROL:
        path = OUT/f"{kind}_{seed}"
        if not (path/"train.done").is_file():
            return False
        d = json.loads((path/"train.done").read_text())
        check_training_version(d,sig())
        assert d["exit"]==0 and d["step"]==2560 and d["config"]["seed"]==seed
        assert d["config"]["kind"]==kind and all(digest(path/k)==h for k,h in d["hashes"].items())
    return True


if __name__=="__main__":
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    cli = argparse.ArgumentParser()
    cli.add_argument("--seed",type=int,choices=loop.SEEDS)
    args = cli.parse_args()
    if args.seed:
        if complete(args.seed):
            print("verified completed seed",args.seed)
        else:
            worker(args.seed)
    else:
        evaluate()
