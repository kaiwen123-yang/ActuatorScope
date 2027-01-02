from mx_tsrun import FILES,Task,DIR,Path,os,TOP,CASES,tag
from ts_fast import measure
F=FILES+("ts_fast.py","tt_repair.py","mx_yadirect.py","mx_ttexec.py","mx_ttplan.py",
      TOP/"experiments/r39/ts_update.md",DIR/"ttlast/summary/done.json",
      *(DIR/k/tag(r,i)/"done.json"for k in ("ttplan","ttexec")for r,i,*_ in CASES))
def plan():return {"summary":Task("mx_tsrapid.py",("loaded-one",),files=F,cpu=3)}
if __name__=="__main__":measure(Path(os.environ["MX_OUT"]),"loaded-one")
