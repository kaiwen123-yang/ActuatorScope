"""Allow training on the signed fitting fold while the simulation queue finishes other folds."""
from mx_flow import DIR,TOP,verify_graph,summary,verify
from qx_queue import state
from pathlib import Path
import os,sys,time,subprocess as sp,shlex
def follow():
    # Poll receipts, not elapsed wall time. Never run on a partially measured fitting group.
    while True:
        s=summary(DIR/"zsdata")
        assert not s["failed"] and state("zsdata")in ("active","done")
        groups=("ztbasis","ztpeaks","zsalign","ztpilot")
        statuses=list(map(state,groups))
        assert not set(statuses)&{"failed","incomplete","ambiguous"}
        if all(x=="done"for x in statuses)and all((DIR/"zsdata"/("fit"+str(j))/"done.json").exists()for j in range(0,432,2)):break
        time.sleep(4.)
    for k in groups:verify_graph(k,True)
    for i in range(0,432,2):
        for p in ("pfit","fit"):verify(DIR/"zsdata"/(p+str(i)))
    sp.run([sys.executable,"-B","tools/r39/zk_pool.py","start","ztprod","zsdata:23:0",
              "ztfit:2:2","ztgrade:4:4:zsdata,ztfit"],check=True)
if __name__=="__main__":
    assert os.environ["CODEX_HOOK"]=="0"and Path.cwd()==TOP
    if sys.argv[1]=="start":
        folder=DIR/"ztfollow";folder.mkdir()
        s="source "+shlex.quote(str(DIR.parents[1]/"env.sh"))+" || exit 1; export CODEX_HOOK=0; cd "+shlex.quote(str(TOP))+" || exit 1; "
        s+=shlex.join([sys.executable,"-Bu",__file__,"join"])+" >"+shlex.quote(str(folder/"log"))+" 2>&1; rc=$?; echo $rc >"+shlex.quote(str(folder/"exit"))+"; exit $rc"
        sp.run(["tmux","new-session","-d","-s","as39-ztfollow","bash -c "+shlex.quote(s)],check=True)
    else:follow()
