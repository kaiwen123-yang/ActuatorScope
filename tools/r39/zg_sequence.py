"""Finish the delay sweep only after supplementary transfer and original clock verification."""
from pathlib import Path
import time,os,sys,shlex,subprocess as sp
from mx_flow import TOP,DIR,verify_graph
from qx_queue import state
def follow():
    while True:
        s=state("zftransfer")
        if s=="done":break
        assert s in ("absent","active"),s
        if (DIR/"zffollow/exit").exists():assert int((DIR/"zffollow/exit").read_text())==0
        time.sleep(3.)
    verify_graph("zftransfer",True)
    sp.run([sys.executable,"-B","tools/r39/zk_pool.py","start","zgschedule","zgwait:24:0",
          "zghold:16:0:zgwait","zgclock:20:1:zghold"],check=True)
if __name__=="__main__":
    assert os.environ["CODEX_HOOK"]=="0"and Path.cwd()==TOP
    if sys.argv[1]=="start":
        d=DIR/"zgfollow";d.mkdir(exist_ok=True);q=shlex.quote
        assert not any(d.iterdir()) and not sp.run(["tmux","has-session","-t","=as39-zgfollow"],capture_output=True).returncode==0
        run="source "+q(str(DIR.parents[1]/"env.sh"))+" || exit 1; export CODEX_HOOK=0; cd "+q(str(TOP))+" || exit 1; "
        run+=shlex.join([sys.executable,"-Bu",__file__,"work"])+" >"+q(str(d/"log"))+" 2>&1; rc=$?; echo $rc >"+q(str(d/"exit"))+"; exit $rc"
        sp.run(["tmux","new-session","-d","-s","as39-zgfollow","bash","-c",run],check=True)
    else:follow()
