"""Auto-join the original QX chain, including a paired score after the time-isolated stage."""
from pathlib import Path
import subprocess as sp,os,time,shlex,sys,fcntl
from qx_queue import state,DIR,LOG,TOP,GRAPH,verify_graph
def after(k):
    while state(k)=="active":time.sleep(3)
    if state(k)!="done":raise RuntimeError(k+" "+state(k))
    verify_graph(k,True)
def run():
    with (LOG/"follow.lock").open("a")as f:
        fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        while state("qxclock")=="absent":
            if sp.run(["tmux","has-session","-t","=as39-qx-queue"],capture_output=True).returncode:break
            time.sleep(3)
        # Paired early/probe scoring is independent of timer success.
        while state("qxclock")=="active":time.sleep(3)
        for k in ("qxarena","qxearly","qxsense"):after(k)
        if state("qxjoin")=="absent":sp.run(["bash","tools/r39/mx_tmux.sh","qxjoin","--workers","1"],check=True)
        after("qxjoin")
if __name__=="__main__":
    if sys.argv[1]=="run":run()
    else:
        assert sys.argv[1]=="start"and Path.cwd()==TOP
        path=LOG/("follow"+str(time.time_ns()));q=shlex.quote
        s="source "+q(str(DIR.parents[1]/"env.sh"))+" || exit 1; export CODEX_HOOK=0; cd "+q(str(TOP))+" || exit 1; "
        s+=shlex.join([sys.executable,"-Bu",__file__,"run"])+" >"+q(str(path)+".log")+" 2>&1; rc=$?; echo $rc >"+q(str(path)+".exit")+"; exit $rc"
        sp.run(["tmux","new-session","-d","-s","as39-qx-follow","bash -c "+q(s)],check=True)
        print(path.name)
