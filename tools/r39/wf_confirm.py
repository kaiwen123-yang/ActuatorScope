"""Link signed WF search, pricing, control, scoring and isolated lookup measurements, without job timeouts."""
import json,shlex,sys,os,subprocess as sp,time
from pathlib import Path
from wa_follow import DIR,TOP,SRC,digest,graph,running,wait
from qx_queue import state
from mx_flow import verify_graph
SOURCE=DIR/"wajoin_expected"
DEST=DIR/"wfconfirm"
ACTIONS=("wfread:2:2","wfgrade:2:2:wfread")
CLOCK=("wfclock:1:1",)
def inputs():
    return {f.name:digest(f)for f in [Path(__file__).resolve(),SOURCE/"plan.json",
      *(SRC/n for n in ("wf_sim.py","wf_sensor.cu","wa_follow.py","wa_pool.py","mx_wfprice.py","mx_wfread.py","mx_wfgrade.py","mx_wfclock.py"))]}
def run():
    e=SOURCE/"exit"
    while not e.is_file()or not e.stat().st_size:
        if not running("as39-wajoin_expected"):
            if not e.exists()or not e.stat().st_size:raise RuntimeError("lost WF pricing")
        time.sleep(5.)
    assert int(e.read_text())==0
    verify_graph("wfprice",True)
    for header,tasks in (("fourpacket",ACTIONS),("fourclock",CLOCK)):
        assert inputs()==json.loads((DEST/"inputs.json").read_text())
        sp.run([sys.executable,"-Bu",str(SRC/"wa_pool.py"),"start",header,*tasks],check=True)
        wait(header)
        for k in graph(tasks):
            assert state(k)=="done"
            verify_graph(k,True)
def start():
    assert Path.cwd()==TOP and os.environ["CODEX_HOOK"]=="0"and not DEST.exists()
    assert running("as39-wajoin_expected")or int((SOURCE/"exit").read_text())==0
    assert all(state(k)=="absent"for k in graph(ACTIONS+CLOCK))
    DEST.mkdir()
    (DEST/"inputs.json").write_text(json.dumps(inputs(),indent=2))
    q=shlex.quote;paths=os.pathsep.join(map(str,(DIR.parents[1]/"mj",TOP,TOP/"tools",TOP/"tools/r36",SRC)))
    s="umask 077; source "+q(str(DIR.parents[1]/"env.sh"))+" || exit 1; export CODEX_HOOK=0 PYTHONPATH="+q(paths)+"; cd "+q(str(TOP))+" || exit 1; "
    s+=shlex.join([sys.executable,"-Bu",__file__,"run"])+" >"+q(str(DEST/"log"))+" 2>&1; rc=$?; echo $rc >"+q(str(DEST/"exit"))+"; exit $rc"
    sp.run(["tmux","new-session","-d","-s","as39-wfconfirm","bash -c "+q(s)],check=True)
    print("registered",ACTIONS,CLOCK)
if __name__=="__main__":
    command=sys.argv[1]if len(sys.argv)>1 else "status"
    if command=="run":run()
    elif command=="start":start()
    else:
        assert command=="status"
        print((DEST/"log").read_text()[-500:])
        print((DEST/"exit").read_text()if (DEST/"exit").exists()else running("as39-wfconfirm"))
