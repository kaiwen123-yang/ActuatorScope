"""Single-use tmux hand-off for multiple predecessor graphs. No retries or time limit."""
import os,sys,subprocess as sp,time
from pathlib import Path
import mx_flow as flow

def active(name):
    return sp.call(["tmux","has-session","-t","="+name],stderr=sp.DEVNULL)==0

def wait_for(graph):
    flow.validate_name(graph)
    root=flow.DIR
    while True:
        wrappers=list(root.glob(graph+".wrapper.??????"))
        if len(wrappers)==1:
            code=wrappers[0].with_name(wrappers[0].name+".exit")
            if code.exists()and code.stat().st_size:
                assert code.read_text().strip()=="0",graph+" wrapper failed"
                flow.verify_graph(graph,True)
                return
            if active("as39-mx-"+graph):
                time.sleep(3)
                continue
        if len(wrappers)>1:raise RuntimeError("Multiple predecessors: "+graph)
        if active("as39-dxlink-"+graph)or active("as39-dxjoin-"+graph):
            time.sleep(3)
            continue
        raise RuntimeError("Predecessor has no active session or valid wrapper: "+graph)

def run(names,graph,workers,gpus):
    assert os.environ.get("CODE") and Path(os.environ["CODE"]).resolve()==flow.TOP
    assert 1<=int(workers)<=25 and 0<=int(gpus)<=int(workers)
    assert graph not in names.split(",")and names
    for k in (graph,*names.split(",")):flow.validate_name(k)
    log=flow.DIR/("after."+graph)
    if sys.argv[1]=="start":
        assert not log.exists()and not (flow.DIR/graph).exists()
        assert (flow.SRC/("mx_"+graph+".py")).exists()
        # Preserve the project environment even when an older tmux server is running.
        import shlex
        cmd=("source "+shlex.quote(str(flow.DIR.parents[1]/"env.sh"))+" && cd "+
             shlex.quote(str(flow.TOP))+" && exec "+shlex.join([sys.executable,"-Bu",str(Path(__file__).resolve()),
               "run",names,graph,workers,gpus]))
        sp.run(["tmux","new-session","-d","-s","as39-dxjoin-"+graph,"bash","-c",cmd],check=True)
    elif sys.argv[1]=="run":
        log.mkdir()
        with (log/"log").open("w")as f:
            os.dup2(f.fileno(),1);os.dup2(f.fileno(),2)
            try:
                for k in names.split(","):
                    print("waiting",k,flow.now())
                    wait_for(k)
                sp.run(["bash","tools/r39/mx_tmux.sh",graph,"--workers",workers,"--gpus",gpus],check=True)
            except BaseException:
                (log/"exit").write_text("1\n");raise
            (log/"exit").write_text("0\n")
    else:raise ValueError(sys.argv[1])
if __name__=="__main__":run(*sys.argv[2:])
