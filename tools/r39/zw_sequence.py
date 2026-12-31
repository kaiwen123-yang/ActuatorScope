"""After the full local response models, run decision fitting and the held sensitivity comparison."""
from pathlib import Path
from qx_queue import state
from mx_flow import DIR,TOP,verify_graph
import time,os,sys,subprocess as sp,shlex
def launch():
    while True:
        stage=state("ztfit")
        if stage=="done":break
        assert stage in ("active","absent"),stage
        if (DIR/"ztfollow/exit").exists():assert int((DIR/"ztfollow/exit").read_text())==0
        time.sleep(5.)
    verify_graph("ztfit",True)
    sp.run([sys.executable,"-Bu","tools/r39/zk_pool.py","start","zwprod","zsdata:23:0",
            "zwfit:2:2","zwgrade:2:2:zsdata,zwfit"],check=True)
if __name__=="__main__":
    assert Path.cwd()==TOP and os.environ["CODEX_HOOK"]=="0"
    if sys.argv[1]=="start":
        d=DIR/"zwfollow";d.mkdir()
        q=shlex.quote
        cmd="source "+q(str(DIR.parents[1]/"env.sh"))+" || exit 1; export CODEX_HOOK=0; cd "+q(str(TOP))+" || exit 1; "
        cmd+=shlex.join([sys.executable,"-Bu",__file__,"work"])+" >"+q(str(d/"log"))+" 2>&1; rc=$?; echo $rc >"+q(str(d/"exit"))+"; exit $rc"
        sp.run(["tmux","new-session","-d","-s","as39-zwfollow","bash -c "+q(cmd)],check=True)
    else:launch()
