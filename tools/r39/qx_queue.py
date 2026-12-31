"""Receipt-gated QX queue. Use 'start' for a fresh run, 'continue' to join existing wrappers.
No wall-clock expiry. Do not restart failed graphs. Keep timed runs isolated.
"""
from pathlib import Path
import subprocess as sp,sys,os,time,shlex,fcntl,json
from mx_flow import DIR,TOP,summary,verify_graph
GRAPH={
 "qxmenu":("",14,0),"qxfit":("",4,4),
 "qxcross":("qxmenu",16,0),"qxarena":("qxmenu qxfit",16,4),
 "qxearly":("qxmenu",8,0),"qxsense":("qxfit",15,0),
 "qxdelta":("qxcross",1,0),"qxscore":("qxarena qxdelta",2,0),
 "qxclock":("qxearly qxsense qxscore",25,0)}
LOG=DIR/"qx_queue"
def state(k):
    path=DIR/k
    wraps=list(DIR.glob(k+".wrapper.??????"))
    if not wraps:
        if path.exists():return "incomplete"
        return "absent"
    if len(wraps)!=1:return "ambiguous"
    flag=Path(str(wraps[0])+".exit")
    if not flag.exists()or not flag.stat().st_size:
        rc=sp.run(["tmux","has-session","-t","=as39-mx-"+k],capture_output=True).returncode
        return "active"if rc==0 else "incomplete"
    a=summary(path)
    return "done"if int(flag.read_text())==0 and a["state"]=="complete" and not a["running"] and a["done"]==a["total"]else "failed"
def run():
    with (LOG/"queue.lock").open("a")as f:
        fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        ok=set();bad=set()
        while len(ok|bad)<len(GRAPH):
            active=[];todo=[]
            for k in GRAPH:
                if k in ok|bad:continue
                status=state(k)
                if status=="done":
                    verify_graph(k,True);ok.add(k)
                elif status=="absent":todo.append(k)
                elif status=="active":active.append(k)
                else:bad.add(k);print(k,status,flush=True)
            cpu=sum(GRAPH[k][1]for k in active);gpu=sum(GRAPH[k][2]for k in active)
            for k in todo:
                deps,c,g=GRAPH[k];need=set(deps.split())
                if need&bad:bad.add(k);print(k,"blocked",flush=True);continue
                if not need<=ok or cpu+c>25 or gpu+g>4:continue
                assert state(k)=="absent"
                sp.run(["bash","tools/r39/mx_tmux.sh",k,"--workers",str(c),"--gpus",str(g)],check=True)
                cpu+=c;gpu+=g
            if len(ok|bad)<len(GRAPH):time.sleep(3.)
        if bad:raise RuntimeError(sorted(bad))
if __name__=="__main__":
    action=sys.argv[1];assert action in ("start","continue","status","verify","run")
    if action in ("status","verify"):
        for k in GRAPH:
            s=state(k);print(k,s)
            if action=="verify":assert s=="done";verify_graph(k,True)
    elif action=="run":run()
    else:
        if action=="start":assert all(state(k)=="absent"for k in GRAPH)
        assert Path.cwd()==TOP and os.environ["CODEX_HOOK"]=="0"
        LOG.mkdir(exist_ok=True)
        assert sp.run(["tmux","has-session","-t","=as39-qx-queue"],capture_output=True).returncode
        path=LOG/("run"+str(time.time_ns()))
        q=shlex.quote
        s="source "+q(str(DIR.parents[1]/"env.sh"))+" || exit 1; export CODEX_HOOK=0; cd "+q(str(TOP))+" || exit 1; "
        s+=shlex.join([sys.executable,"-Bu",__file__,"run"])+" >"+q(str(path)+".log")+" 2>&1; rc=$?; echo $rc >"+q(str(path)+".exit")+"; exit $rc"
        sp.run(["tmux","new-session","-d","-s","as39-qx-queue","bash -c "+q(s)],check=True)
        print("started",path.name)
