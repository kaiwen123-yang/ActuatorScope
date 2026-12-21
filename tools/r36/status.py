"""Read the campaign journal without starting workers."""
from common import *
def main():
    verify()
    state=RUN/"state"
    if (state/"campaign.json").exists():print((state/"campaign.json").read_text().strip())
    for n in [1,8,2,4]:
        files=list((RUN/"models/long").glob(f"*_*_*_{n}.pt"))
        print("H records",n*12,"finished",len(files),"/24")
    # Report completed artifacts, never infer liveness from a tmux session or an old campaign flag.
    for stage,pattern,goal in (("d2","*.pt",27),("d3","*.pt",60),("d4","*.pt",165),
                              ("d11","*.pt",72),("d14","*.npz",12),("d15","*.npz",128),
                              ("d16","*.pt",24),("d17v2","*.npz",36),("d19","*.npz",12)):
        print(stage,pattern,"artifacts",len(list((RUN/"dr"/stage).glob(pattern))),"/",goal)
    summaries=[f"d{i}" for i in range(1,20)]+["d7b","d11axis","d19gpu"]
    pending=[]
    for name in summaries:
        source=OUT/(name+".json")
        public=TOP/"experiments/r36"/source.name
        if not source.exists() or not public.exists() or sha(source)!=sha(public):
            pending.append(name)
    print("D matching reports",len(summaries)-len(pending),"/",len(summaries),"missing or different",pending)
    print("last source revision", (RUN/"base").read_text().strip() if (RUN/"base").exists() else "local only")
    for p in sorted(state.glob("AS-R36*.published")):print(p.stem,p.read_text().strip())
if __name__=="__main__":main()
