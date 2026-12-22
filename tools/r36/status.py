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
        paths=list((RUN/"dr"/stage).glob(pattern))
        if stage=="d3":
            # E7 shares D3's cache folder. Do not count its shifted donors twice.
            donors=[f for f in paths if f.name.startswith("source_") and any(f"_{i}_" in f.stem for i in range(3671,3677))]
            print("E7 extra rotated trunks",len(donors),"/",12)
            paths=[p for p in paths if p not in donors]
        print(stage,pattern,"artifacts",len(paths),"/",goal)
    summaries=[f"d{i}" for i in range(1,20)]+["d7b","d11axis","d19gpu"]
    pending=[]
    for name in summaries:
        source=OUT/(name+".json")
        public=TOP/"experiments/r36"/source.name
        if not source.exists() or not public.exists() or sha(source)!=sha(public):
            pending.append(name)
    print("D matching reports",len(summaries)-len(pending),"/",len(summaries),"missing or different",pending)
    for stage,pattern,goal in (("layers_strict","*.npz",36),("fit","*.json",33),("repeat","*.npz",12),
                              ("gates","*.json",18),("e10","rows_*.npz",8),("control","*.json",12),
                              ("factor12","*.npz",8),("retest13","rows_*.npz",8),("clock14","*.json",2),
                              ("held15","*.npz",72),("feedback17","choices*.npz",2),
                              ("veto18","results*.npz",3),("grid19","results*.npz",3)):
        print("E",stage,pattern,"artifacts",len(list((RUN/"er"/stage).glob(pattern))),"/",goal)
    expected=[f"e{i}" for i in range(1,20)]+["e9robust","e19audit"]
    missing=[]
    for key in expected:
        a=OUT/(key+".json")
        b=TOP/"experiments/r36"/a.name
        if not a.exists() or not b.exists() or sha(a)!=sha(b):missing.append(key)
    print("E matching reports",len(expected)-len(missing),"/",len(expected),"missing or different",missing)
    for folder,pattern,count in (("uncertain20","*_[0-9][0-9][0-9].npz",192),("uncertain20/fit","*.npz",15),
        ("uncertain20/onset","*_[0-9][0-9][0-9].npz",96),("uncertain20/onset/phase_v2","picks_*.npz",96),
        ("uncertain20/rep009","picks_*.npz",96),("six/choice","*.npz",256),("six/feedback","*.npz",256),
        ("six/guard24v2","*.npz",128),("six/alloc25","*.npz",128),("six/refine25","*.npz",128),("six/rep106","*.npz",128)):
        print(folder,pattern,len(list((RUN/"er"/folder).glob(pattern))),"/",count)
    new=["e20data","e20audit","e25v","e25r"]+["e20"+k for k in "abcdef"]+[f"e{i}" for i in range(21,26)]
    pending=[]
    for key in new:
        a=OUT/(key+".json")
        b=TOP/"experiments/r36"/a.name
        if not a.exists() or not b.exists() or sha(a)!=sha(b):pending.append(key)
    print("E20 to E25 matching reports",len(new)-len(pending),"/",len(new),"missing or different",pending)
    print("last source revision", (RUN/"base").read_text().strip() if (RUN/"base").exists() else "local only")
    for p in sorted(state.glob("AS-R36*.published")):print(p.stem,p.read_text().strip())
if __name__=="__main__":main()
