"""Supplementary analyses only after timing. Original executor verifies internal dependencies."""
import os,sys,time,subprocess as sp,shlex
from pathlib import Path
import qx_queue as runner
from mx_flow import TOP,DIR
runner.GRAPH={"qyfast":("",25,0),"qyfactor":("qyfast",21,0),"qydecomp":("qyfast",1,0)}
runner.LOG=DIR/"qy_extra"
if __name__=="__main__":
    if sys.argv[1]=="run":runner.run()
    else:
        assert sys.argv[1]=="start" and runner.state("qyfast")in ("active","done")
        assert Path.cwd()==TOP and os.environ["CODEX_HOOK"]=="0"
        runner.LOG.mkdir(exist_ok=True);path=runner.LOG/("run"+str(time.time_ns()))
        q=shlex.quote
        s="source "+q(str(DIR.parents[1]/"env.sh"))+" || exit 1; export CODEX_HOOK=0; cd "+q(str(TOP))+" || exit 1; "
        s+=shlex.join([sys.executable,"-Bu",__file__,"run"])+" >"+q(str(path)+".log")+" 2>&1; rc=$?; echo $rc >"+q(str(path)+".exit")+"; exit $rc"
        sp.run(["tmux","new-session","-d","-s","as39-qy-extra","bash -c "+q(s)],check=True)
        print(path.name)
