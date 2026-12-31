"""Start the signed, held-out ranking study only after the measured clock study."""
from pathlib import Path
import sys,time,os,subprocess as sp,shlex
from qx_queue import state
from mx_flow import TOP,DIR,verify_graph
def wait_and_run():
    required=("zftransfer","zgwait","zghold","zgclock")
    while True:
        states=[state(k)for k in required]
        if all(k=="done"for k in states):break
        if set(states)&{"incomplete","failed","ambiguous"}:raise RuntimeError(dict(zip(required,states)))
        for tag in ("zgfollow","zkchain_zgschedule"):
            p=DIR/tag/"exit"
            if p.is_file()and p.stat().st_size and int(p.read_text()):raise RuntimeError(tag)
        time.sleep(3.)
    for k in required:verify_graph(k,True)
    sp.run([sys.executable,"-B","tools/r39/zk_pool.py","start","zhrank","zhdata:24:0","zhfit:4:4:zhdata",
            "zhcheck:4:4:zhfit","zhtrial:24:0:zhcheck"],check=True)
if __name__=="__main__":
    assert os.environ["CODEX_HOOK"]=="0"and Path.cwd()==TOP
    if sys.argv[1]=="start":
        d=DIR/"zhfollow";d.mkdir();q=shlex.quote
        cmd="source "+q(str(DIR.parents[1]/"env.sh"))+" || exit 1; export CODEX_HOOK=0; cd "+q(str(TOP))+" || exit 1; "
        cmd+=shlex.join([sys.executable,"-Bu",__file__,"run"])+" >"+q(str(d/"log"))+" 2>&1; rc=$?; echo $rc >"+q(str(d/"exit"))+"; exit $rc"
        sp.run(["tmux","new-session","-d","-s","as39-zhfollow","bash","-c",cmd],check=True)
    else:wait_and_run()
