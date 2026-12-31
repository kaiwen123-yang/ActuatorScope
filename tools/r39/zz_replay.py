"""Reproduce the Z series in a separate, prepared D57 namespace. No original receipt is overwritten.
This launcher does not migrate inputs, change the old sources, open external evaluation, publish or train by default.
"""
from pathlib import Path
import dataclasses,os,sys,subprocess as sp,shlex,json,time,importlib
RUNS=(
 "zkspan:3:0 zkprofile:17:0 zkfit:4:4 zkcheck:4:4:zkfit",
 "zkbench:20:0 zkstate:4:4:zkbench zkinfo:4:4:zkstate zkreset:17:0:zkstate",
 "zkcone2:22:0",
 "zkconesum:1:0 zkwitness:6:0:zkconesum zkcontrol:15:0 zkactive:9:0 zkhold:9:0:zkcontrol",
 "zldata:19:0 zlpreload:6:0 zlfit:4:4:zldata",
 "zlgrade2:4:4 zlpilot:17:0 zlprice:8:0",
 "zltrial:16:0 zmloop:8:0 zlrepeat:15:0:zltrial",
 "zmsearch:14:0 zmshadow:10:0",
 "zmtrial:23:0",
 "zmclock:25:0",
 "zmtimecheck:9:0 zmextra:15:0",
 "znclock:20:1",
 "zncheck:20:1",
 "zpdata:23:0",
 "zpseal:15:0 zpdecay:4:4 zpgrade:4:4:zpdecay,zpseal",
 "zqjac2:2:0 zqaxes:1:0 zqrisk:4:4 zqscore:4:4:zqrisk zrearly:18:0",
 "zrlate:23:0 zrgate:1:0:zrlate",
 "zsdata:23:0 ztbasis:1:0 ztpeaks:1:0",
 "zsalign:1:0 ztpilot:1:1:zsalign zwpilot:2:2 ztfit:2:2 zwfit:2:2:zwpilot",
 "ztgrade:2:2 zwgrade:2:2 zydata:17:0",
 "zupilot:12:0 zufuture:10:0:zupilot zvparity:1:1 zyfit:3:3 zygrade:3:3:zyfit",
 "zxprice:22:0",
 "zxtrial:22:0",
 "zytrial:23:0",
 "zaoffer:22:0 zatrial:22:0:zaoffer",
 "zzclock:20:1",
 "zbfield:23:0 zdlimits:1:0 zdslide:1:0 zbrobust:1:0:zbfield",
 "zcnoise:24:0 zcsurvive:8:0:zcnoise",
 "zfcase:1:0 zfstep:1:0:zfcase zfnoise:8:0:zfstep",
 "zetrial:24:0",
 "zzextra:20:1",
 "zftransfer:24:0",
 "zgwait:24:0 zghold:16:0:zgwait zgclock:20:1:zghold",
 "zhdata:24:0 zhfit:4:4:zhdata zhcheck:4:4:zhfit zhtrial:24:0:zhcheck",
 "zipre:24:0 zihold:16:0:zipre ziclock:20:1:zihold",
 "zjswitch:24:0 zjclock:24:1:zjswitch",
 "zjfuture:24:0 zjpool:1:0",
 "zjrisk:24:0")
def names():
    seen=set()
    for line in RUNS:
        for rule in line.split():
            g,c,a,*deps=rule.split(":")
            assert g not in seen and 1<=int(c)<=25 and 0<=int(a)<=4
            assert not deps or set(deps[0].split(","))<=seen
            assert Path(__file__).with_name("mx_"+g+".py").is_file()
            seen.add(g)
    return seen
def clip_stress(a,d,models,reader):
    # Same computation as the six selective post-failure repairs, applied before signing any simulated outcome.
    from zp_move import legal,record,physics,learned,forecast,pool,feasible,np
    q=legal(a,d,models,reader)
    peaks=abs(q["move"]).max((-1,-2))
    for j in np.flatnonzero(peaks>.005001):
        assert j>=10
        p=record(a,d,models);b,G=physics(p)
        lift,_,_=learned(p[0],p[1],b[0],G,reader)
        scale=.005/peaks[j];v=q["move"][j:j+1]*scale
        z=forecast(b,lift,v,p[2],*pool(b,v))
        for name in ("move","delta","zero","trace","corrected"):q[name][j]=z[name][0]
        q["angles"][j]*=scale
        q["valid"][j]=feasible(z["delta"][0].max(0))
    assert abs(q["move"]).max()<=.005001
    return q
def dispatch(g,*args):
    out=Path(os.environ["MX_OUT"])
    if g=="zkcone2":
        import mx_zkcone as cone
        assert list(args)==["summary"]
        cone.json=json
        cone.grade(out)
    elif g=="zpdata":
        import mx_zpdata as layer
        assert args[0]=="prepare"
        layer.legal=clip_stress
        layer.target(args[1],int(args[2]),out)
    else:raise ValueError(g)
def clean_run(g,c,a):
    from mx_flow import DIR,run
    assert not (DIR/g).exists()and g in ("zpdata","zkcone2")
    mod=importlib.import_module("mx_"+g)
    tasks=mod.plan();changed=0
    for k,q in list(tasks.items()):
        if (g=="zkcone2"and k=="summary")or(g=="zpdata"and k.startswith("p")):
            tasks[k]=dataclasses.replace(q,script="zz_replay.py",args=("dispatch",g,*q.args),
                   files=(*q.files,q.script,"zz_replay.py"))
            changed+=1
    assert changed==(1 if g=="zkcone2"else 184)
    # Only this fresh process has the adapted graph. Its manifest records the actual dispatcher and inputs.
    mod.plan=lambda:tasks
    run(g,int(c),int(a),False)
def drive():
    from mx_flow import DIR,TOP,verify_graph
    from qx_queue import state
    assert (DIR/"zzfresh").is_dir()
    for i,line in enumerate(RUNS):
        tag="zzfresh_%02d"%i
        rules=line.split();first=rules[0].split(":")
        print("starting",tag,line,flush=True)
        if first[0]in ("zpdata","zkcone2"):
            # The outer runner is already detached in tmux. Emit the usual wrapper exit receipt.
            import tempfile
            assert len(rules)==1
            desc,path=tempfile.mkstemp(dir=DIR,prefix=first[0]+".wrapper.")
            os.close(desc)
            target=DIR/(first[0]+".wrapper."+Path(path).name.split(".")[-1][:6])
            assert not target.exists()
            Path(path).rename(target)
            cmd=[sys.executable,"-Bu",__file__,"graph",*first];target.write_text(shlex.join(cmd)+"\n")
            with Path(str(target)+".log").open("x")as h:
                proc=sp.run(cmd,stdout=h,stderr=sp.STDOUT,cwd=TOP)
            Path(str(target)+".exit").write_text(str(proc.returncode)+"\n")
            proc.check_returncode();verify_graph(first[0],True)
        else:
            sp.run([sys.executable,"-Bu","tools/r39/zk_pool.py","start",tag,*rules],check=True)
            rc=DIR/("zkchain_"+tag)/"exit"
            while not rc.exists()or not rc.stat().st_size:
                if sp.run(["tmux","has-session","-t","=as39-zk-"+tag],capture_output=True).returncode:
                    if not rc.exists()or not rc.stat().st_size:raise RuntimeError(tag)
                time.sleep(3.)
            assert int(rc.read_text())==0,tag
        assert all(state(z.split(":")[0])=="done"for z in rules)
def start():
    from mx_flow import DIR,TOP
    from qx_queue import state
    assert Path.cwd()==TOP and os.environ.get("CODEX_HOOK")=="0"
    graphs=names()
    assert all(state(k)=="absent"for k in graphs),"use an independent prepared output root"
    for k in ("qymenu","qydecomp","jxcal2","kvworld","ofmenu"):
        assert (DIR/k/"manifest.json").exists(),k
    home=DIR/"zzfresh";home.mkdir()
    q=shlex.quote
    paths=os.pathsep.join(map(str,(DIR.parents[1]/"mj",TOP,TOP/"tools",TOP/"tools/r36",TOP/"tools/r39")))
    s="umask 077; source "+q(str(DIR.parents[1]/"env.sh"))+" || exit 1; export CODEX_HOOK=0 PYTHONPATH="+q(paths)+"; cd "+q(str(TOP))+" || exit 1; "
    s+=shlex.join([sys.executable,"-Bu",__file__,"run"])+" >"+q(str(home/"log"))+" 2>&1; rc=$?; echo $rc >"+q(str(home/"exit"))+"; exit $rc"
    sp.run(["tmux","new-session","-d","-s","as39-fresh-series","bash -c "+s],check=True)
if __name__=="__main__":
    assert __debug__
    action=sys.argv[1]if len(sys.argv)>1 else "plan"
    if action=="plan":
        print(len(names()),"graphs",len(RUNS),"groups");print("\n".join(RUNS))
    elif action=="dispatch":dispatch(*sys.argv[2:])
    elif action=="graph":clean_run(*sys.argv[2:])
    elif action=="start":start()
    elif action=="run":drive()
    else:raise ValueError(action)
