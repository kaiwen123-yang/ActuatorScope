"""D57 V reproduction. Plan is public, actual launch requires an isolated, staged copy of the signed Y inputs."""
import os,sys
from pathlib import Path
STAGES=(
 "vcbase:12:0 vbdata:9:0 vaprep:4:4",
 "vcref:12:0 vbfit:3:3 vbcheck:1:0:vbfit",
 "vamask:4:4 vdmain:9:0 vdextra:12:0",
 "vaissue:4:4 vegrade:1:0 vepose:7:0 vfpaired:12:0",
 "vagrade:4:4 vorecheck:1:0 vibase:8:0",
 "vgclock:22:0",
 "viref:10:0 vicontrol:15:0",
 "vigrade:1:0 vjrepeat:17:0",
 "vkclock:22:0",
 "vlclock:22:0",
 "vmbound:4:4 vmcorrect:1:0:vmbound vnbase:21:0",
 "vnref:10:0 vncontrol:15:0",
 "vngrade:1:0",
 "vppair:18:0 vpfit:4:4",
 "vpgrade:1:0")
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
    from vc_queue import main as call,location,state,TOP
    labels=["cleanv%02d"%j for j in range(len(STAGES))]
    assert mode in ("verify","start")and Path.cwd()==TOP and os.environ.get("CODEX_HOOK")=="0"
    if mode=="start":
        assert all(state(k)=="absent"for k in nodes)
        assert all(not location(q)[0].exists()for q in labels)
        assert all(state(k)=="done"for k in ("yyclosed","ypgrade","ybfit","zkstate","jxfit","jxcal2","yhgrade","ws7net"))
    for j,(label,row)in enumerate(zip(labels,STAGES)):
        if mode=="start":call("start",label,labels[j-1]if j else "-",*row.split())
        else:call("verify",label)
if __name__=="__main__":
    assert __debug__
    main(sys.argv[1]if len(sys.argv)>1 else"plan")
