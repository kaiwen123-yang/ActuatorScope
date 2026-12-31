"""Offline completion-driven Y queue. One tmux session may await any number of registered parent queues."""
from mx_flow import DIR,TOP,SRC,verify_graph,digest
from zk_pool import graph,run
from qx_queue import state
from pathlib import Path
import json,os,subprocess as sp,re,shlex,sys,time
def location(k):
    assert re.fullmatch("[a-z][a-z0-9_]+",k)
    if k.startswith("wajoin_"):
        return DIR/k,"as39-"+k
    return DIR/("yaqueue_"+k),"as39-ya-"+k
def inputs(groups):
    return {name:digest(SRC/name)for name in ["mx_flow.py","zk_pool.py","ya_queue.py","mx_tmux.sh",
                            *("mx_"+key+".py"for key in groups)]}
def running(tm):
    return sp.run(["tmux","has-session","-t","="+tm],capture_output=True).returncode==0
def wait(k):
    p,tm=location(k);rc=p/"exit"
    while not rc.exists()or not rc.stat().st_size:
        if not running(tm)and not (rc.exists()and rc.stat().st_size):raise RuntimeError(("lost session",k))
        time.sleep(4.)
    if int(rc.read_text())!=0:raise RuntimeError(("failed parent",k))
def main(mode,k,*rules):
    assert __debug__ and os.environ["CODEX_HOOK"]=="0"and TOP==Path.cwd()
    assert not k.startswith("wajoin_")
    b,tm=location(k)
    if mode=="start":
        deps=[]if rules[0]=="-"else rules[0].split(",")
        plan=graph(rules[1:])
        assert not b.exists()and all(t.startswith("y")and state(t)=="absent"for t in plan)
        for dep in deps:
            p,z=location(dep)
            assert (p/"plan.json").is_file()and (running(z)or ((p/"exit").is_file()and int((p/"exit").read_text())==0))
        b.mkdir()
        (b/"plan.json").write_text(json.dumps(plan,indent=2))
        (b/"upstream.json").write_text(json.dumps(dict(wait=deps,files=inputs(plan)),indent=2))
        q=shlex.quote
        path=os.pathsep.join(map(str,(DIR.parents[1]/"mj",TOP,TOP/"tools",TOP/"tools/r36",SRC)))
        cmd="umask 077; source "+q(str(DIR.parents[1]/"env.sh"))+" || exit 1; export CODEX_HOOK=0 PYTHONPATH="+q(path)+"; cd "+q(str(TOP))+" || exit 1; "
        cmd+=shlex.join([sys.executable,"-Bu",str(SRC/"ya_queue.py"),"run",k])+" >"+q(str(b/"log"))+" 2>&1; rc=$?; echo $rc >"+q(str(b/"exit"))+"; exit $rc"
        sp.run(["tmux","new-session","-d","-s",tm,"bash -c "+q(cmd)],check=True)
        print(k,deps,list(plan));return
    p=json.loads((b/"upstream.json").read_text());jobs=json.loads((b/"plan.json").read_text())
    if mode=="run":
        for h in p["wait"]:
            wait(h);print("verified upstream",h,flush=True)
        assert p["files"]==inputs(jobs)
        run(b);return
    assert mode in ("status","verify")
    for t in jobs:
        print(t,state(t))
        if mode=="verify":
            verify_graph(t,True)
            assert (b/"exit").is_file()and int((b/"exit").read_text())==0 and p["files"]==inputs(jobs)
if __name__=="__main__":main(*sys.argv[1:])
