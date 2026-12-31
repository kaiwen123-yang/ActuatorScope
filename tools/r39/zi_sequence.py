"""Join the final independent menu evaluation, then run the pre-computation comparison and clock."""
from pathlib import Path
import sys,time,os,subprocess as sp,shlex
from qx_queue import state
from mx_flow import TOP,DIR,verify_graph
def join():
    while state("zhtrial")!="done":
        s=state("zhtrial")
        assert s in ("absent","active","done"),s
        p=DIR/"zkchain_zhrank/exit"
        if p.is_file()and p.stat().st_size and int(p.read_text()):raise RuntimeError("check rank queue")
        time.sleep(4.)
    verify_graph("zhtrial",True)
    sp.run([sys.executable,"-B","tools/r39/zk_pool.py","start","ziprior","zipre:24:0",
            "zihold:16:0:zipre","ziclock:20:1:zihold"],check=True)
if __name__=="__main__":
    assert os.environ["CODEX_HOOK"]=="0"and Path.cwd()==TOP
    if sys.argv[1]=="start":
        d=DIR/"zifollow";d.mkdir();q=shlex.quote
        cmd="source "+q(str(DIR.parents[1]/"env.sh"))+" || exit 1; export CODEX_HOOK=0; cd "+q(str(TOP))+" || exit 1; "
        cmd+=shlex.join([sys.executable,"-Bu",__file__,"work"])+" >"+q(str(d/"log"))+" 2>&1; rc=$?; echo $rc >"+q(str(d/"exit"))+"; exit $rc"
        sp.run(["tmux","new-session","-d","-s","as39-zifollow","bash","-c",cmd],check=True)
    else:join()
