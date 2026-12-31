"""Dependency supervisor for signed R39 development runs. No wall-clock expiry.
Example: python -B tools/r39/zk_pool.py start bcore zkfit:4:4 zkcheck:4:4:zkfit
"""
import sys,re,os,shlex,subprocess as sp,json,fcntl,time
from pathlib import Path
from mx_flow import DIR,TOP,verify_graph,SRC
from qx_queue import state
def graph(args):
    jobs={}
    for a in args:
        k,c,g,*links=a.split(":");c=int(c);g=int(g)
        assert re.fullmatch("[a-z][a-z0-9_]+",k) and len(links)<=1
        deps=links[0].split(",") if links else []
        assert (SRC/("mx_"+k+".py")).is_file()
        assert k not in jobs and set(deps)<=set(jobs) and 0<c<=25 and 0<=g<=4
        jobs[k]=(c,g,deps)
    assert jobs
    return jobs
def run(folder):
    jobs=json.loads((folder/"plan.json").read_text())
    with (folder/"lock").open("a")as f:
        fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        ok=set();bad=set()
        while len(ok|bad)<len(jobs):
            running=[];pending=[]
            for k in jobs:
                if k in ok|bad:continue
                mode=state(k)
                if mode=="done":
                    try:verify_graph(k,True);ok.add(k)
                    except Exception as e:bad.add(k);print(k,"verification",repr(e))
                elif mode=="absent":pending.append(k)
                elif mode=="active":running.append(k)
                else:print(k,mode);bad.add(k)
            cpu=sum(jobs[k][0] for k in running);gpu=sum(jobs[k][1] for k in running)
            for k in pending:
                c,g,deps=jobs[k]
                if bad.intersection(deps):bad.add(k);print(k,"blocked");continue
                if set(deps)-ok or c+cpu>25 or g+gpu>4:continue
                assert state(k)=="absent"
                sp.run(["bash","tools/r39/mx_tmux.sh",k,"--workers",str(c),"--gpus",str(g)],check=True)
                cpu+=c;gpu+=g
            if len(ok|bad)<len(jobs):time.sleep(2.)
        if bad:raise RuntimeError(sorted(bad))
if __name__=="__main__":
    action,tag,*args=sys.argv[1:]
    assert re.fullmatch("[a-z][a-z0-9_]+",tag)and os.environ["CODEX_HOOK"]=="0"and Path.cwd()==TOP
    base=DIR/("zkchain_"+tag)
    if action=="run":run(base)
    elif action in ("status","verify"):
        for k in json.loads((base/"plan.json").read_text()):
            print(k,state(k))
            if action=="verify":assert state(k)=="done";verify_graph(k,True)
    elif action=="start":
        plan=graph(args)
        assert all(state(k)in ("active","absent","done")for k in plan)
        base.mkdir()
        (base/"plan.json").write_text(json.dumps(plan,indent=2))
        q=shlex.quote
        s="source "+q(str(DIR.parents[1]/"env.sh"))+" || exit 1; export CODEX_HOOK=0; cd "+q(str(TOP))+" || exit 1; "
        s+=shlex.join([sys.executable,"-Bu",__file__,"run",tag])+" >"+q(str(base/"log"))+" 2>&1; rc=$?; echo $rc >"+q(str(base/"exit"))+"; exit $rc"
        sp.run(["tmux","new-session","-d","-s","as39-zk-"+tag,"bash -c "+q(s)],check=True)
        print(tag,list(plan))
    else:raise ValueError(action)
