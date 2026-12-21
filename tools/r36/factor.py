"""Matched loss control after the signed-pair result. Existing signed weights stay frozen."""
from worldfit import *
import worldfit

class Matched(nn.Module):
    kind="signed_pair"
    def __init__(self,mode):
        super().__init__()
        self.inner=BankNet(mode)
    def forward(self,*args):
        return self.inner(*args)

def run(seed):
    verify();seed_all(seed);th.set_num_threads(1);th.cuda.set_per_process_memory_fraction(.25)
    rows,par,stats=load("S")
    tests={k:load(k,stats)[:2] for k in ("dev","shift")}
    folder=RUN/"models/physical3"
    for kind in ("plain","scrambled"):
        seed_all(seed);net=Matched(kind).cuda()
        loss=fit(net,rows,par,seed)
        dst=folder/f"{seed}_{kind}_pair.pt"
        th.save(dict(net=net.inner.state_dict(),seed=seed,loss=loss),dst)
        checknet=BankNet(kind).cuda()
        checknet.load_state_dict(th.load(dst,weights_only=True)["net"])
        result={k:evaluate(checknet.eval(),*t) for k,t in tests.items()}
        save(dst.with_suffix(".npz"),**result,sig=np.array(sha(Path(worldfit.__file__))+sha(Path(__file__))))
        print("PAIRED",kind,seed,result["shift"].mean(0),flush=True)

def summary():
    tab={}
    for split in ("dev","shift"):
        scores={}
        for k in ("plain","scrambled","signed"):
            for suf in ("","_pair"):
                tag=k+suf
                packs=[np.load(RUN/'models/physical3'/f"{s}_{tag}.npz") for s in SEEDS]
                expected=sha(Path(worldfit.__file__))+sha(Path(__file__) if tag in ("plain_pair","scrambled_pair") else Path(__file__).with_name("worlds.py"))
                check(all(p["sig"].item()==expected for p in packs),"wrong bank score")
                scores[tag]=np.stack([p[split] for p in packs])
        gains={}
        for name,a,b in [("attention_at_pair","signed_pair","plain_pair"),
                         ("time_order_at_pair","signed_pair","scrambled_pair"),
                         ("pair_at_plain","plain_pair","plain"),("pair_at_signed","signed_pair","signed"),
                         ("interaction","signed_pair","signed")]:
            diff=scores[a]-scores[b]
            if name=="interaction":diff-=scores["plain_pair"]-scores["plain"]
            seed=diff[:,:,4].mean(1)
            d=diff.mean(0)
            rng=np.random.default_rng(362014)
            ci=np.quantile(np.concatenate([d[rng.integers(0,2048,(200,2048)),4].mean(1) for _ in range(50)]),[.025,.975])
            gains[name]=dict(regret_delta=float(d[:,4].mean()),paired95=ci.tolist(),seeds=seed.tolist(),
                effect_delta=float(d[:,3].mean()),under_rate_change=float(d[:,8].mean()))
        tab[split]=dict(regret={k:float(a[:,:,4].mean()) for k,a in scores.items()},contrasts=gains)
    report("factor",parents_per_split=2048,results=tab)
if __name__=="__main__":
    if sys.argv[1]=="score":summary()
    else:run(int(sys.argv[1]))
