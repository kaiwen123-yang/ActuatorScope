"""Read the campaign journal without starting workers."""
from common import *
def main():
    verify()
    state=RUN/"state"
    if (state/"campaign.json").exists():print((state/"campaign.json").read_text().strip())
    for n in [1,8,2,4]:
        files=list((RUN/"models/long").glob(f"*_*_*_{n}.pt"))
        print("H records",n*12,"finished",len(files),"/24")
    print("last source revision", (RUN/"base").read_text().strip() if (RUN/"base").exists() else "local only")
    for p in sorted(state.glob("AS-R36*.published")):print(p.stem,p.read_text().strip())
if __name__=="__main__":main()
