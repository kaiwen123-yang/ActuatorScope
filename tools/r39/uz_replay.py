"""D57 U chains after the release of V. No wall-clock job cutoffs."""
import os,sys
from pathlib import Path
STAGES=(
 "uawire:20:0 uaprep:4:4",
 "ubbranch:20:0 uamask:4:4",
 "ublate:20:0 uaprice:4:4",
 "udbase:21:0 ucnet:3:3",
 "udref:10:0 ucswap:7:0 ucgrade:1:0 uaval:4:4",
 "ueplan:21:0 uhvalue:4:4",
 "ueexec:21:0 uhcheck:4:4",
 "uegrade:1:0 ufnoise:20:0",
 "ugsolve:21:0 uggrade:21:0:ugsolve",
 "ujbase:22:0",
 "ujref:10:0 ujrun:15:0",
 "ujgrade:1:0 ukall:22:0:ujgrade",
 "ukfit:3:3 uktest:1:0:ukfit unwhy:1:0",
 "umplan:22:0 uqfit:3:3",
 "umact:18:0 uqtest:1:0",
 "utclock:4:0",
 "urverified:24:0",
 "uwclock:12:0",
 "uxclock:16:0",
 "uywindow:4:0")
def order():
    prev=set();mapping={}
    for line in STAGES:
        block={}
        for rule in line.split():
            k,c,g,*rest=rule.split(":")
            assert k not in mapping and int(c)<=25 and int(g)<=4
            assert Path(__file__).with_name("mx_"+k+".py").is_file()
            extra=rest[0].split(",")if rest else []
            block[k]=set(extra)|{a for b in extra for a in block[b]}
            mapping[k]=prev|block[k]
        prev.update(block)
    return mapping
def main(mode):
    nodes=order()
    if mode=="plan":
        for j,row in enumerate(STAGES):print(j+1,row)
        print(len(nodes),"graphs",len(STAGES),"batches");return
    from uc_queue import main as call,location,state,TOP
    labels=["cleanu%02d"%j for j in range(len(STAGES))]
    assert mode in ("verify","start")and Path.cwd()==TOP and os.environ.get("CODEX_HOOK")=="0"
    if mode=="start":
        assert all(state(k)=="absent"for k in nodes)
        assert all(not location(q)[0].exists()for q in labels)
        assert all(state(k)=="done"for k in ("vfpaired","vdmain","vbfit","vngrade","vmcorrect","yyclosed","ypgrade","ybfit","zkstate","jxfit","jxcal2","yhgrade","ws7net"))
    for j,(label,row)in enumerate(zip(labels,STAGES)):
        if mode=="start":call("start",label,labels[j-1]if j else "-",*row.split())
        else:call("verify",label)
if __name__=="__main__":
    assert __debug__
    main(sys.argv[1]if len(sys.argv)>1 else"plan")
