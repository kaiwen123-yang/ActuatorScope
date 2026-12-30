"""D57 offline NR queue. Clean replay only. Check signed receipts before every hand-off.
Invoke status on the original sealed run. start launches a detached tmux worker with no deadline.
"""
from mx_flow import DIR,TOP,summary,verify,verify_graph,digest,now
from pathlib import Path
import shlex,os,subprocess as sp,json,time,sys,fcntl
from dx_after import active
# A single queue prevents several independent launchers from overbooking the same pool.
# Admission is in CPU workers and concurrent GPU processes, not physical GPU count.
PLAN={
"nrcases":("",10,0),"nrdata":("",15,0),
"nrfit":("nrdata",4,4),"nrtrial":("nrdata",19,0),
"nrgrade":("nrfit",1,0),"nrcause":("nrgrade",4,4),
"nrjoint":("nrtrial nrcause",2,0),"nrresult":("nrjoint",1,0),
"nrtrade":("nrtrial nrcause",2,0),"nraxis":("nrtrade",1,0),"nrstress":("nrresult",10,0),
"nrconfirm":("nrresult",20,0),"nrerrors":("nrresult",1,0),
"nrvisit":("nrcases nrresult",3,0),"nrproof":("nrconfirm",8,0),
"nrceiling":("nrconfirm nrresult",1,0),
"nrclock":("nrconfirm nrstress nrproof nrerrors nraxis nrvisit nrceiling",22,0),
"nrfast":("nrclock",22,0),"nrshared":("nrfast",22,0),"nrsecond":("nrshared",22,0),
"nrcost":("nrtrade",3,3),"nrunseen":("nrcost nrsecond",22,0),"nrtest":("nrunseen",2,0),"nrtail":("nrtest",1,0)}
LOG=DIR/"nr_handoff"
def validate():
    available=set()
    for key,(deps,cpu,gpu)in PLAN.items():
        assert set(deps.split())<=available and 1<=cpu<=25 and 0<=gpu<=min(4,cpu)
        assert (TOP/"tools/r39"/("mx_"+key+".py")).is_file()
        available.add(key)
    assert len(available)==24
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
    # Accept only the recorded NR joint summary failure, and only with the two sealed predictions.
    if key=="nrjoint"and rc==1 and s["failed"]==["summary"]and s["done"]==2:
        if "could not be broadcast"not in (root/"summary/run001/log").read_text():raise ValueError(key)
        if full:
            for path,h in json.loads((root/"manifest.json").read_text())["inputs"].items():assert digest(Path(path))==h
            for j in ("s4050021","s4050022"):verify(root/j)
        return "reduced-by-nrresult"
    if key=="nrrevisit"and rc==1 and sorted(s["failed"])==["d0","d1"]and not s["done"]:
        for j in s["failed"]:
            assert "object is not subscriptable"in (root/j/"run001/log").read_text()
        return "superseded-by-nrvisit"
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
                assert s in ("verified","reduced-by-nrresult")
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
            if mode=="verify":assert value in ("verified","reduced-by-nrresult")
        if (DIR/"nrrevisit").exists():print("nrrevisit",state("nrrevisit",mode=="verify"))
    elif mode=="start":
        assert Path.cwd().resolve()==TOP and os.environ["CODEX_HOOK"]=="0"
        assert all(state(k)=="absent"for k in PLAN)
        LOG.mkdir()
        cmd="source "+shlex.quote(str(DIR.parents[1]/"env.sh"))+" && cd "+shlex.quote(str(TOP))+" && export CODEX_HOOK=0 && exec "+shlex.join([sys.executable,"-Bu",str(Path(__file__).resolve()),"run"])
        sp.run(["tmux","new-session","-d","-s","as39-nr-handoff","bash","-c",cmd],check=True)
    elif mode=="run":
        try:run()
        except BaseException:
            (LOG/"exit").write_text("1\n");raise
        (LOG/"exit").write_text("0\n")
    else:raise ValueError(mode)
