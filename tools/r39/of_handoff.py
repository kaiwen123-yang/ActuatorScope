"""D57 offline OF queue. Clean replay only. Check signed receipts before every hand-off.
Invoke status on the original sealed run. start launches a detached tmux worker with no deadline.
"""
from mx_flow import DIR,TOP,summary,verify,verify_graph,digest,now
from pathlib import Path
import shlex,os,subprocess as sp,json,time,sys,fcntl
from dx_after import active
# A single queue prevents several independent launchers from overbooking the same pool.
# Admission is in CPU workers and concurrent GPU processes, not physical GPU count.
PLAN={
"ofdata":("",17,0),"ofcases":("",8,0),
"offit":("ofdata ofcases",4,4),"ofrisk":("offit",6,0),"ofgrade":("ofrisk",2,0),
"ofbranch":("ofgrade",17,0),"oftrain":("ofbranch",4,4),
"ofmenu":("oftrain",16,0),"ofcompare":("oftrain",4,0),"ofjudge":("ofcompare",1,0),
"ofpick":("ofmenu ofcompare",12,0),"ofcontrol":("ofpick",16,0),
"ofsummary":("ofcontrol",1,0),"ofwitness":("ofsummary",14,0),
"ofhold":("ofjudge",9,0),"ofrouter":("oftrain",4,4),
"ofroute":("ofhold ofrouter",5,0),"ofrep":("ofroute",1,0),
"ofclock":("ofrep ofwitness",16,0),"ofquarter":("ofclock ofwitness",20,0),
"ofspeed":("ofquarter ofclock",16,0),
"oftransfer":("ofspeed",12,0),
"ofadapt":("oftransfer",4,4),"ofswap":("ofadapt",2,0),
"ofhit":("ofswap ofwitness",18,0)}
LOG=DIR/"of_handoff"
def validate():
    available=set()
    for key,(deps,cpu,gpu)in PLAN.items():
        assert set(deps.split())<=available and 1<=cpu<=25 and 0<=gpu<=min(4,cpu)
        assert (TOP/"tools/r39"/("mx_"+key+".py")).is_file()
        available.add(key)
    assert len(available)==25
def state(key,full=False):
    root=DIR/key;s=summary(root)
    wrappers=list(DIR.glob(key+".wrapper.??????"))
    if len(wrappers)>1:raise ValueError(key+" multiple launchers")
    if not wrappers:
        if active("as39-dxjoin-"+key):return "waiting"
        if not root.exists():return "absent"
        raise ValueError(key+" missing wrapper")
    q=Path(str(wrappers[0])+".exit")
    if not q.exists()or not q.stat().st_size:
        if active("as39-mx-"+key):return "active"
        raise ValueError(key+" no live worker and no exit code")
    rc=int(q.read_text())
    if not rc and s["state"]=="complete":
        if full:verify_graph(key,True)
        return "verified"if full else"complete"
    raise RuntimeError((key,rc,s["state"],s["failed"]))
def run():
    log=LOG/"queue.log"
    with log.open("a") as fp:
        os.dup2(fp.fileno(),1);os.dup2(fp.fileno(),2)
        fcntl.flock(fp,fcntl.LOCK_EX|fcntl.LOCK_NB)
        pending=list(PLAN);done=set();running=set()
        while pending or running:
            for k in list(running):
                s=state(k,True)
                if s=="active":continue
                assert s=="verified"
                print(now(),k,s,flush=True);running.remove(k);done.add(k)
            cpu=sum(PLAN[k][1]for k in running);gpu=sum(PLAN[k][2]for k in running)
            for k in list(pending):
                deps,c,g=PLAN[k]
                if not set(deps.split())<=done or cpu+c>25 or gpu+g>4:continue
                if state(k)!="absent":raise RuntimeError((k,"refuse duplicate"))
                sp.run(["bash","tools/r39/mx_tmux.sh",k,"--workers",str(c),"--gpus",str(g)],check=True)
                running.add(k);pending.remove(k);cpu+=c;gpu+=g
            if running:time.sleep(3)
            elif pending:raise RuntimeError("unresolved dependency")
        print(now(),"complete",len(done),flush=True)
if __name__=="__main__":
    validate();mode=sys.argv[1]
    if mode in ("status","verify"):
        for key in PLAN:
            value=state(key,mode=="verify");print(key,value)
            if mode=="verify":assert value=="verified"
    elif mode=="start":
        assert Path.cwd().resolve()==TOP and os.environ["CODEX_HOOK"]=="0"
        assert all(state(k)=="absent"for k in PLAN)
        LOG.mkdir()
        cmd="source "+shlex.quote(str(DIR.parents[1]/"env.sh"))+" && cd "+shlex.quote(str(TOP))+" && export CODEX_HOOK=0 && exec "+shlex.join([sys.executable,"-Bu",str(Path(__file__).resolve()),"run"])
        sp.run(["tmux","new-session","-d","-s","as39-of-handoff","bash","-c",cmd],check=True)
    elif mode=="run":
        try:run()
        except BaseException:
            (LOG/"exit").write_text("1\n");raise
        (LOG/"exit").write_text("0\n")
    else:raise ValueError(mode)
