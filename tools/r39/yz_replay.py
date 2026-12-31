"""Print or run a fresh Y chain after installing the original W receipts. No wall-clock expiry."""
from pathlib import Path
import os,sys,subprocess as sp
SRC=Path(__file__).resolve().parent
STEPS=(
 "yapilot:1:0 yadirect:5:0 yaports:20:0:yapilot",
 "yafactor:8:0 yeprep:4:4",
 "yarisk:5:0 ybbank:14:0 yemask:4:4",
 "ycscene:19:0 ybfit:4:4",
 "ybpredict:4:4 ycbench:18:0",
 "ybgrade:2:0 ycforecast:4:4 yjdata:12:0",
 "yccheck:5:0 ycplan:16:0 ydfit:4:4",
 "ycexec:19:0 ydpredict:4:4",
 "ycgrade:1:0 ydgrade:2:0 yeact:4:4",
 "ygrank:3:0 yfmeasure:10:0 yegrade:4:4",
 "ygtable:1:0 yforacle:2:0 yffit:4:4 ynbasis:2:0 yhscene:14:0",
 "yhseries:16:0 yfpredict:2:2 yiprep:2:2",
 "yhbench:16:0 yfgrade:2:0 yimask:4:4",
 "yhplan:19:0 yiact:4:4",
 "yhexec:19:0 yigrade:4:4",
 "yhgrade:1:0 yhcase:1:0:yhgrade yjfit:4:4 ykbase:17:0",
 "ykstress:5:0 yjpredict:4:4 ylbank:15:0",
 "ylplan:16:0 yjcheck:2:0 yjgrade:2:0 ykforecast:4:4",
 "ylexec:19:0 ynfit:4:4",
 "ylgrade:1:0 ykplan:18:0 ynpredict:4:4",
 "ykexec:18:0 yngrade:2:0 ypprep:4:4",
 "ykgrade:1:0 yobank:8:0 yqbank:10:0 ypmask:4:4",
 "yofixed:19:0 ypact:4:4",
 "yorun:19:0 ypgrade:4:4",
 "yofinal:1:0 yqplan:18:0 yrfixed:2:0",
 "yqexec:19:0 yrreview:1:0 ymcheck:2:1",
 "yqgrade:1:0 yractive:1:0",
 "ymclock:21:1",
 "yrgrade:1:0 ytpool:1:0 yufactors:1:0:ytpool yvplan:20:0",
 "yvexec:22:0 yvgrade:1:0:yvexec ywcheck:1:0 ywposture:3:0:ywcheck",
 "yxauthority:2:0 yrspeed:1:0 yyfinite:3:0:yxauthority",
 "yyrepeat:3:0 yyaxis:1:0:yyrepeat",
 "yrclock:21:1",
 "yvnoise:1:0 yytransfer:20:0 yvchoice:1:0",
 "yywire:20:0 yyforward:20:0:yywire",
 "yyclosed:24:0")
def order():
    first=set();mapping={}
    for line in STEPS:
        block={}
        for item in line.split():
            g,c,j,*deps=item.split(":")
            assert g not in mapping and (SRC/("mx_"+g+".py")).is_file(),g
            assert 1<=int(c)<=25 and 0<=int(j)<=4
            d=deps[0].split(",")if deps else []
            block[g]=set(d)|{a for b in d for a in block[b]}
            mapping[g]=first|block[g]
        first.update(block)
    return mapping
def start():
    from mx_flow import DIR,TOP
    from qx_queue import state
    from ya_queue import main,location
    assert Path.cwd()==TOP and os.environ["CODEX_HOOK"]=="0"
    assert all(state(k)=="absent"for k in order())
    assert all(not location("clean%02d"%i)[0].exists()for i in range(len(STEPS)))
    assert all(state(k)=="done"for k in ("wameasure","wykernel","ws7net","wabase","wdtrial","wypredict","wtbasis"))
    for i,row in enumerate(STEPS):
        label="clean%02d"%i
        main("start",label,"clean%02d"%(i-1)if i else "-",*row.split())
    print("run tools/r39/yz_replay.py verify in the same environment when all stages are complete")
if __name__=="__main__":
    assert __debug__
    arg=sys.argv[1]if len(sys.argv)>1 else "plan"
    if arg=="plan":
        print(len(order()),"graphs in",len(STEPS),"stages")
        for i,step in enumerate(STEPS):print("%02d"%i,step)
    elif arg=="start":start()
    elif arg=="verify":
        from ya_queue import main
        for i in range(len(STEPS)):main("verify","clean%02d"%i)
    else:raise ValueError(arg)
