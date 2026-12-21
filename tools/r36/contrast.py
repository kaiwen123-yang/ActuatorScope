"""D2. Matched 128-world mean, normalization, time and posterior ablations."""
from common import *
import torch as t
import worldfit as old
import sys

ROOT=RUN/"dr/d2"
NAMES=("mean","signed","unit","add","resid","reverse","flat","mean_flat","absolute")
SETS=("dev","shift","repeat","repeat_shift","extra_shift")

def evidence(msg,mode):
    mean=t.ones_like(msg)/msg.size(1)
    if mode in ("mean","mean_flat"):return mean
    if mode=="signed":return msg
    if mode=="add":return mean+msg
    if mode=="absolute":msg=msg.abs()
    if mode=="reverse":msg=msg.flip(1)
    z=msg-msg.mean(1,keepdim=True)
    # L1 cap one. Smoothly suppress sub-resolution evidence.
    z=z/(.10+z.abs().sum(1,keepdim=True))
    return z if mode=="unit" else mean+z

class Model(old.BankNet):
    def __init__(self,mode):
        super().__init__("signed_pair")
        self.mode=mode
    def forward(self,x,w,ev,msg,par):
        if self.mode in ("flat","mean_flat"):w=t.full_like(w,1./w.shape[1])
        return super().forward(x,w,ev,evidence(msg,self.mode),par)

def digest():
    return [sha(Path(__file__)),sha(Path(old.__file__)),sha(TOP/"tools/r36/worlds.py"),sha(TOP/"tools/r36/pilot.py")]

def main(seed):
    verify();t.set_num_threads(1);t.cuda.set_per_process_memory_fraction(.245)
    ROOT.mkdir(parents=True,exist_ok=True)
    source,par,stats=old.load("S")
    checks={k:sha(DATA/"bank"/(k+".pt")) for k in ("S",*SETS)}
    tests={k:old.load(k,stats)[:2] for k in SETS}
    for mode in NAMES:
        p=ROOT/f"{seed}_{mode}.pt";f=p.with_suffix(".json")
        sign=dict(code=digest(),seed=seed,mode=mode,sources=checks)
        if f.exists():
            rec=json.loads(f.read_text())
            check(rec["signature"]==sign and rec["checkpoint"]==sha(p) and rec["score"]==sha(p.with_suffix(".npz")),"mismatch")
            continue
        old.seed_all(seed)
        net=Model(mode).cuda()
        loss=old.fit(net,source,par,seed)
        tmp=p.with_suffix(".part")
        t.save(dict(net=net.state_dict(),signature=sign),tmp);tmp.replace(p)
        net.load_state_dict(t.load(p,map_location="cpu",weights_only=True)["net"]);net.eval()
        values={}
        for tag,(x,pars) in tests.items():
            values[tag]=np.vstack([old.evaluate(net,tuple(a[i:i+512] for a in x),pars)
                                   for i in range(0,len(x[0]),512)])
        save(p.with_suffix(".npz"),**values)
        write(f,dict(signature=sign,loss=loss,checkpoint=sha(p),score=sha(p.with_suffix(".npz"))))
        print("DONE",mode,seed,[round(a[:,4].mean(),6) for a in values.values()],flush=True)

def pair(d,base):
    check(len(d)==len(base),"paired")
    diff=d-base
    u=diff.mean(0)
    rng=np.random.default_rng(361981)
    interval=np.quantile(np.concatenate([u[rng.integers(0,len(u),(100,len(u))),4].mean(1)
                        for _ in range(100)]),[.025,.975])
    return dict(regret=float(u[:,4].mean()),interval=interval.tolist(),seed_changes=diff[:,:,4].mean(1).tolist(),
       under=float(u[:,8].mean()),peak_err=float(u[:,2].mean()),effect=float(u[:,3].mean()))

def score():
    verify();rows={};metrics={};comp={}
    for seed in SEEDS:
        for mode in NAMES:
            f=ROOT/f"{seed}_{mode}.json";rec=json.loads(f.read_text())
            check(rec["signature"]["code"]==digest() and sha(f.with_suffix(".npz"))==rec["score"] and sha(f.with_suffix(".pt"))==rec["checkpoint"],"score receipt")
            with np.load(f.with_suffix(".npz")) as a:
                for k in SETS:rows.setdefault((k,mode),[]).append(a[k])
    for group,keys in [(k,[k]) for k in SETS]+[("repeat_pooled_shift",["repeat_shift","extra_shift"])]:
        v={m:np.concatenate([np.stack(rows[k,m]) for k in keys],1) for m in NAMES}
        metrics[group]={}
        for m,x in v.items():
            check(np.isfinite(x).all(),"finite")
            n=x.shape[1];avg=x.mean((0,1))
            metrics[group][m]=dict(n=n,effect=avg[3],regret=avg[4],peak=avg[2],harm=avg[7],under=avg[8],ess=avg[9],
                tail=float(np.sort(x.mean(0)[:,4])[-int(np.ceil(n*.05)):].mean()))
        comp[group]={}
        for m,b in [("signed","mean"),("unit","signed"),("add","signed"),("resid","mean"),("resid","reverse"),
                     ("resid","absolute"),("flat","resid"),("mean_flat","mean"),("flat","mean_flat")]:
            comp[group][m+"_minus_"+b]=pair(v[m],v[b])
    report("d2",metrics=metrics,pairs=comp,nfits=len(NAMES)*3)
if __name__=="__main__":
    if sys.argv[1]=="score":score()
    else:main(int(sys.argv[1]))
