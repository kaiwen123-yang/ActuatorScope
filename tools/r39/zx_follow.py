"""Wait for signed estimator, direction and sensor baselines. No scheduled termination."""
from pathlib import Path
from qx_queue import state
from mx_flow import DIR,TOP,verify_graph
import time,os,sys,subprocess as sp,shlex
def run():
    required=("ztfit","zwfit","zsdata","ztgrade","zwgrade","zydata")
    while True:
        modes=[state(g)for g in required]
        if all(v=="done"for v in modes):break
        if any(v in ("failed","ambiguous","incomplete")for v in modes):raise RuntimeError(list(zip(required,modes)))
        time.sleep(3.)
    for g in required:verify_graph(g,True)
    sp.run([sys.executable,"-Bu","tools/r39/zk_pool.py","start","zxymodel","zxprice:20:0",
             "zyfit:4:4","zygrade:4:4:zyfit"],check=True)
if __name__=="__main__":
    assert os.environ["CODEX_HOOK"]=="0"and Path.cwd()==TOP
    if sys.argv[1]=="start":
        folder=DIR/"zxfollow";folder.mkdir()
        q=shlex.quote
        s="source "+q(str(DIR.parents[1]/"env.sh"))+" || exit 1; export CODEX_HOOK=0; cd "+q(str(TOP))+" || exit 1; "
        s+=shlex.join([sys.executable,"-Bu",__file__,"join"])+" >"+q(str(folder/"log"))+" 2>&1; rc=$?; echo $rc >"+q(str(folder/"exit"))+"; exit $rc"
        sp.run(["tmux","new-session","-d","-s","as39-zxfollow","bash -c "+q(s)],check=True)
    else:run()
