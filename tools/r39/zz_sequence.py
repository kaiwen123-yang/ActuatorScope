"""Existing ZX/ZY controllers finish first. Recheck on-policy intervention prices, then isolate the timed suite."""
from pathlib import Path
import os,time,sys,subprocess as sp,shlex
from mx_flow import DIR,TOP,verify_graph
from qx_queue import state
def run():
    wait=("zaoffer","zxtrial","zytrial")
    while True:
        modes=[state(g)for g in wait]
        if all(q=="done"for q in modes):break
        assert not set(modes)&{"failed","incomplete","ambiguous"},modes
        time.sleep(3.)
    for g in wait:verify_graph(g,True)
    sp.run([sys.executable,"-Bu","tools/r39/zk_pool.py","start","zzfinal","zatrial:24:0",
            "zzclock:20:1:zatrial"],check=True)
if __name__=="__main__":
    assert Path.cwd()==TOP and os.environ["CODEX_HOOK"]=="0"
    if sys.argv[1]=="start":
        d=DIR/"zzfollow";d.mkdir();q=shlex.quote
        cmd="source "+q(str(DIR.parents[1]/"env.sh"))+" || exit 1; export CODEX_HOOK=0; cd "+q(str(TOP))+" || exit 1; "
        cmd+=shlex.join([sys.executable,"-Bu",__file__,"launch"])+" >"+q(str(d/"log"))+" 2>&1; rc=$?; echo $rc >"+q(str(d/"exit"))+"; exit $rc"
        sp.run(["tmux","new-session","-d","-s","as39-zzfollow","bash -c "+q(cmd)],check=True)
    else:run()
