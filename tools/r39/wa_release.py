"""Start the independent fitting chain as soon as all training parents have content receipts."""
from mx_flow import DIR,TOP,digest,summary,verify,verify_graph,SRC
from mx_wameasure import GROUP,token
from mx_wafit import plan
from qx_queue import state
from pathlib import Path
import time,json,os,shlex,subprocess as sp,sys
BASE=DIR/"wafit_gate"
def pins():
    # All program paths bound before any read of the new calibration or evaluation data.
    return {str(p):digest(p)for p in sorted([Path(__file__).resolve(),SRC/"mx_wafit.py",
        SRC/"wa_train.py",SRC/"wa_fields.py",SRC/"wa_model.py",SRC/"wa_pool.py",SRC/"zk_pool.py",
        DIR/"wameasure"/"manifest.json",DIR/"wapilot"/"summary"/"done.json",DIR/"wabase"/"fit"/"done.json"])}
def count():
    root=DIR/"wameasure"
    active=state("wameasure")
    assert active in ("active","done"),active
    assert not summary(root)["failed"]
    needs=[root/token("fit",i,0)for i in range(GROUP["fit"][1])]
    ready=[t for t in needs if (t/"done.json").exists()]
    if len(ready)==len(needs):
        for q in ready:
            row=json.loads((verify(q)/"result.json").read_text())
            assert row["k"]=="fit"and row["checks"]==2 and row["gap"]<1.e-10
        return len(ready),True
    if active=="done":raise RuntimeError("training records absent")
    return len(ready),False
def follow():
    previous=-1
    while True:
        n,done=count()
        if n!=previous:print("fit receipts",n,flush=True)
        previous=n
        if done:break
        time.sleep(8.)
    assert pins()==json.loads((BASE/"inputs.json").read_text())
    assert state("wafit")=="absent"
    sp.run([sys.executable,"-Bu",str(SRC/"wa_pool.py"),"start","fitting","wafit:4:4"],check=True)
    dest=DIR/"wachain_fitting"/"exit"
    while not dest.exists()or not dest.stat().st_size:
        if sp.run(["tmux","has-session","-t","=as39-wa-fitting"],capture_output=True).returncode:
            if not dest.exists()or not dest.stat().st_size:raise RuntimeError("lost fitting chain")
        time.sleep(6.)
    assert int(dest.read_text())==0
    verify_graph("wafit",True)
def start():
    assert Path.cwd()==TOP and os.environ["CODEX_HOOK"]=="0"
    assert state("wafit")=="absent"and state("wapilot")=="done"
    print(count())
    BASE.mkdir()
    (BASE/"inputs.json").write_text(json.dumps(pins(),indent=2))
    q=shlex.quote;paths=os.pathsep.join(map(str,(DIR.parents[1]/"mj",TOP,TOP/"tools",TOP/"tools/r36",SRC)))
    s="umask 077; source "+q(str(DIR.parents[1]/"env.sh"))+" || exit 1; export CODEX_HOOK=0 PYTHONPATH="+q(paths)+"; cd "+q(str(TOP))+" || exit 1; "
    s+=shlex.join([sys.executable,"-Bu",__file__,"run"])+" >"+q(str(BASE/"log"))+" 2>&1; rc=$?; echo $rc >"+q(str(BASE/"exit"))+"; exit $rc"
    sp.run(["tmux","new-session","-d","-s","as39-wa-gate","bash -c "+q(s)],check=True)
if __name__=="__main__":
    assert __debug__
    mode=sys.argv[1]if len(sys.argv)>1 else "status"
    if mode=="start":start()
    elif mode=="run":follow()
    else:
        assert mode=="status"
        print("training receipts",count(),"fit",state("wafit"))
