"""Join independently launched D57 graph receipts. Runs without an agent, deadline or scheduler service."""
from mx_flow import DIR,SRC,TOP,digest,verify_graph
from qx_queue import state
from pathlib import Path
import sys,os,time,json,shlex,subprocess as sp
from wa_pool import graph
def marker(name):
    return (DIR/"wafit_gate"/"exit","as39-wa-gate")if name=="fitgate"else(DIR/("wachain_"+name)/"exit","as39-wa-"+name)
def running(name):
    return sp.run(["tmux","has-session","-t","="+name],capture_output=True).returncode==0
def wait(name):
    rc,session=marker(name)
    while not rc.exists()or not rc.stat().st_size:
        if not running(session):
            if not rc.exists()or not rc.stat().st_size:raise RuntimeError(("lost parent",name))
        time.sleep(5.)
    if int(rc.read_text())!=0:raise RuntimeError(("upstream failed",name))
def register(doc):
    paths={Path(__file__).resolve(),SRC/"wa_pool.py",SRC/"zk_pool.py"}
    for record in doc:
        paths.update(SRC/("mx_"+k+".py")for k in graph(record[2:]))
    return {p.name:digest(p)for p in paths}
def work(home):
    d=json.loads((home/"plan.json").read_text())
    for deps,name,*rules in d["commands"]:
        for link in deps.split(","):wait(link)
        assert register(d["commands"])==d["inputs"]
        print("verified upstream",deps,flush=True)
        sp.run([sys.executable,"-Bu",str(SRC/"wa_pool.py"),"start",name,*rules],check=True)
        wait(name)
        for k in graph(rules):
            assert state(k)=="done"
            verify_graph(k,True)
def start(home,doc):
    assert not home.exists()
    assert isinstance(doc,list)and doc and os.environ["CODEX_HOOK"]=="0"and Path.cwd()==TOP
    names=set()
    for deps,name,*rules in doc:
        assert name.isalnum()and not marker(name)[0].parent.exists()and name not in names
        assert all(state(k)=="absent"for k in graph(rules))
        for link in deps.split(","):
            rc,tm=marker(link)
            assert link in names or running(tm)or(rc.exists()and int(rc.read_text())==0)
        names.add(name)
    pins=register(doc);home.mkdir()
    (home/"plan.json").write_text(json.dumps(dict(commands=doc,inputs=pins),indent=2))
    q=shlex.quote;paths=os.pathsep.join(map(str,(DIR.parents[1]/"mj",TOP,TOP/"tools",TOP/"tools/r36",SRC)))
    s="umask 077; source "+q(str(DIR.parents[1]/"env.sh"))+" || exit 1; export CODEX_HOOK=0 PYTHONPATH="+q(paths)+"; cd "+q(str(TOP))+" || exit 1; "
    s+=shlex.join([sys.executable,"-Bu",__file__,"run",home.name.split("_")[-1]])+" >"+q(str(home/"log"))+" 2>&1; rc=$?; echo $rc >"+q(str(home/"exit"))+"; exit $rc"
    sp.run(["tmux","new-session","-d","-s","as39-"+home.name,"bash -c "+q(s)],check=True)
    print("registered",home.name,doc)
if __name__=="__main__":
    op,key=sys.argv[1:3];assert key.isalnum()and __debug__
    home=DIR/("wajoin_"+key)
    if op=="run":work(home)
    elif op=="start":start(home,json.loads(sys.argv[3]))
    else:
        assert op=="status"
        print((home/"log").read_text()[-600:])
        print((home/"exit").read_text()if (home/"exit").exists()else running("as39-"+home.name))
