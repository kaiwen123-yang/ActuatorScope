"""Only run the supplementary transfer after timed evaluation finishes."""
from pathlib import Path
import os,time,sys,subprocess as sp,shlex
from mx_flow import DIR,TOP,verify_graph
from qx_queue import state
def follow():
    while True:
        modes=[state(k)for k in ("zetrial","zfnoise","zzextra","zcsurvive")]
        if all(t=="done"for t in modes):break
        assert not set(modes)&{"failed","ambiguous","incomplete"},modes
        time.sleep(4.)
    for k in ("zetrial","zfnoise","zzextra","zcsurvive"):verify_graph(k,True)
    sp.run([sys.executable,"-B","tools/r39/zk_pool.py","start","zfrule","zftransfer:24:0"],check=True)
if __name__=="__main__":
    assert Path.cwd()==TOP and os.environ["CODEX_HOOK"]=="0"
    if sys.argv[1]=="start":
        d=DIR/"zffollow";d.mkdir()
        q=shlex.quote
        script="source "+q(str(DIR.parents[1]/"env.sh"))+" || exit 1; export CODEX_HOOK=0; cd "+q(str(TOP))+" || exit 1; "
        script+=shlex.join([sys.executable,"-Bu",__file__,"work"])+" >"+q(str(d/"log"))+" 2>&1; rc=$?; echo $rc >"+q(str(d/"exit"))+"; exit $rc"
        sp.run(["tmux","new-session","-d","-s","as39-zffollow","bash -c "+q(script)],check=True)
    else:follow()
