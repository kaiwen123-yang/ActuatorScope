"""Independent W namespace. Depend on verified graph content, never a completion deadline."""
import sys,re,os,json,shlex,subprocess as sp
from mx_flow import DIR,TOP,verify_graph
from qx_queue import state
from zk_pool import graph,run
def main(op,tag,*rules):
    assert __debug__ and os.environ["CODEX_HOOK"]=="0"and os.getcwd()==str(TOP)
    assert re.fullmatch("[a-z][a-z0-9_]+",tag)
    base=DIR/("wachain_"+tag)
    if op=="run":return run(base)
    if op in ("status","verify"):
        for k in json.loads((base/"plan.json").read_text()):
            print(k,state(k))
            if op=="verify":
                assert state(k)=="done"
                verify_graph(k,True)
        if op=="verify":assert int((base/"exit").read_text())==0
        return
    assert op=="start"
    plan=graph(rules)
    assert all(k.startswith("w")and state(k)in ("active","absent","done")for k in plan)
    paths=os.pathsep.join(map(str,(DIR.parents[1]/"mj",TOP,TOP/"tools",TOP/"tools/r36",TOP/"tools/r39")))
    q=shlex.quote
    s="umask 077; source "+q(str(DIR.parents[1]/"env.sh"))+" || exit 1; export CODEX_HOOK=0 PYTHONPATH="+q(paths)+"; cd "+q(str(TOP))+" || exit 1; "
    s+=shlex.join([sys.executable,"-Bu",__file__,"run",tag])+" >"+q(str(base/"log"))+" 2>&1; rc=$?; echo $rc >"+q(str(base/"exit"))+"; exit $rc"
    base.mkdir()
    (base/"plan.json").write_text(json.dumps(plan,indent=2))
    sp.run(["tmux","new-session","-d","-s","as39-wa-"+tag,"bash -c "+q(s)],check=True)
    print(tag,list(plan))
if __name__=="__main__":main(*sys.argv[1:])
