"""Join the action-label producer and the independent decay training. No time cutoff."""
import time,os,sys,subprocess as sp,shlex
from mx_flow import DIR,TOP
from qx_queue import state
def join():
    while any(state(g)=="active"for g in ("zpdata","zpdecay")):time.sleep(3.)
    assert state("zpdecay")=="done"and state("zpdata")in ("failed","done")
    # The repair graph validates the precise failed assertion and every earlier input.
    sp.run([sys.executable,"-B","tools/r39/zk_pool.py","start","zpmerge","zpseal:18:0",
        "zpgrade:4:4:zpseal"],check=True)
if __name__=="__main__":
    assert os.environ["CODEX_HOOK"]=="0"
    if sys.argv[1]=="start":
        folder=DIR/"zpfollow";folder.mkdir()
        s="source "+shlex.quote(str(DIR.parents[1]/"env.sh"))+" || exit 1; export CODEX_HOOK=0; cd "+shlex.quote(str(TOP))+" || exit 1; "
        s+=shlex.join([sys.executable,"-Bu",__file__,"join"])+" >"+shlex.quote(str(folder/"log"))+" 2>&1; rc=$?; echo $rc >"+shlex.quote(str(folder/"exit"))+"; exit $rc"
        sp.run(["tmux","new-session","-d","-s","as39-zpfollow","bash -c "+shlex.quote(s)],check=True)
    else:join()
