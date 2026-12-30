"""D57 offline KV queue. Clean replay only. Check signed receipts before every hand-off.
Invoke status on the original sealed run. start launches a detached tmux worker with no deadline.
"""
from mx_flow import DIR,TOP,summary,verify,verify_graph,digest,now
from pathlib import Path
import shlex,os,subprocess as sp,json,time,sys,fcntl
from dx_after import active
# A single queue prevents several independent launchers from overbooking the same pool.
# Admission is in CPU workers and concurrent GPU processes, not physical GPU count.
PLAN={
"kvomx":("",3,3),"kvworld":("",12,0),"kvbound":("",9,0),
"kvest":("kvworld",1,1),"kvlocal":("kvomx",2,2),"kvblend":("kvlocal",3,0),
"kvroll":("kvworld",2,2),"kvpeak":("kvroll",2,2),
"kvcauses":("kvbound kvest kvpeak",9,0),"kvpaired":("kvcauses",6,0),
"kvpairfix":("kvpaired",1,0),"kvcounter":("kvpairfix",1,0),
"kvmatch":("kvcounter",13,0),"kvmatched":("kvmatch",1,0),"kvrepeat":("kvmatched",1,0),
"kvlive":("kvbound kvest kvpeak",16,0),"kvfast":("kvlive",18,0),
"kvguard":("kvfast",18,0),"kvdiagnose":("kvguard kvrepeat",1,0)}
EXCEPTIONS={
  "kvcauses":("summary",72,"AssertionError"),
  "kvpaired":("add5",71,"Arrays are not equal"),
  "kvpairfix":("summary",1,"KeyError: 't0'"),
  "kvmatch":("summary",144,"name 'student' is not defined")}
LOG=DIR/"kv_handoff"
def validate():
    available=set()
    for key,(deps,cpu,gpu)in PLAN.items():
        assert set(deps.split())<=available and 1<=cpu<=25 and 0<=gpu<=min(4,cpu)
        assert (TOP/"tools/r39"/("mx_"+key+".py")).is_file()
        available.add(key)
def state(key,full=False):
    root=DIR/key;s=summary(root)
    wrappers=list(DIR.glob(key+".wrapper.??????"))
    if len(wrappers)>1:raise ValueError(key+" multiple launchers")
    if not wrappers:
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
    if key not in EXCEPTIONS or rc!=1 or s["state"]!="failed":raise RuntimeError((key,s["state"],rc))
    job,n,detail=EXCEPTIONS[key]
    if s["failed"]!=[job]or s["done"]!=n:raise RuntimeError((key,s["failed"],s["done"]))
    msg=(root/job/"run001/log").read_text()
    if detail not in msg:raise ValueError((key,"new failure"))
    if full:
        m=json.loads((root/"manifest.json").read_text())
        for path,sha in m["inputs"].items():assert digest(Path(path))==sha
        for k,task in m["spec"].items():
            p=root/k
            if k in s["failed"]+s["blocked"]:continue
            verify(p)
            assert json.loads((p/"done.json").read_text())["deps"]=={j:digest(root/j/"done.json")for j in task["deps"]}
    return "historical"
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
                assert s in ("verified","historical")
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
        for key in PLAN:print(key,state(key,mode=="verify"))
    elif mode=="start":
        assert Path.cwd().resolve()==TOP and os.environ["CODEX_HOOK"]=="0"
        assert all(state(k)=="absent"for k in PLAN)
        LOG.mkdir()
        cmd="source "+shlex.quote(str(DIR.parents[1]/"env.sh"))+" && cd "+shlex.quote(str(TOP))+" && export CODEX_HOOK=0 && exec "+shlex.join([sys.executable,"-Bu",str(Path(__file__).resolve()),"run"])
        sp.run(["tmux","new-session","-d","-s","as39-kv-handoff","bash","-c",cmd],check=True)
    elif mode=="run":
        try:run()
        except BaseException:
            (LOG/"exit").write_text("1\n");raise
        (LOG/"exit").write_text("0\n")
    else:raise ValueError(mode)
