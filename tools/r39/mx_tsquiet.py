"""Repeat the actual two-cut host-clock test without competing experiment workers."""
from mx_tsrun import Task,FILES,DIR,measure,Path,os
def plan():
    return {"summary":Task("mx_tsquiet.py",("alone",),files=FILES+(DIR/"tsrun/summary/done.json",),cpu=3)}
if __name__=="__main__":measure(Path(os.environ["MX_OUT"]),"alone")
