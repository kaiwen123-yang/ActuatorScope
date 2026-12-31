"""Run QY via the same verified dependency loop; no wall-clock limit."""
import sys,os,time,subprocess as sp,shlex
from pathlib import Path
import qx_queue as runner
from mx_flow import TOP,DIR,verify_graph
runner.GRAPH={"qyfit":("",4,4),"qymenu":("",19,0),
              "qyarena":("qyfit qymenu",24,4),"qyscore":("qyarena",2,0),
              "qyfast":("qyscore",25,0)}
runner.LOG=DIR/"qy_queue"
if __name__=="__main__":
    cmd=sys.argv[1]
    if cmd in ("status","verify"):
        for k in runner.GRAPH:
            s=runner.state(k);print(k,s)
            if cmd=="verify":assert s=="done";verify_graph(k,True)
    elif cmd=="run":runner.run()
    else:
        assert cmd in ("start","continue")and Path.cwd()==TOP and os.environ["CODEX_HOOK"]=="0"
        if cmd=="start":assert all(runner.state(k)=="absent"for k in runner.GRAPH)
        for k in runner.GRAPH:assert (TOP/"tools/r39"/("mx_"+k+".py")).is_file()
        runner.LOG.mkdir(exist_ok=True);path=runner.LOG/("run"+str(time.time_ns()))
        q=shlex.quote
        s="source "+q(str(DIR.parents[1]/"env.sh"))+" || exit 1; export CODEX_HOOK=0; cd "+q(str(TOP))+" || exit 1; "
        s+=shlex.join([sys.executable,"-Bu",__file__,"run"])+" >"+q(str(path)+".log")+" 2>&1; rc=$?; echo $rc >"+q(str(path)+".exit")+"; exit $rc"
        sp.run(["tmux","new-session","-d","-s","as39-qy-queue","bash -c "+q(s)],check=True)
        print(path.name)
