"""Inspect the W dependency order with just the checkout.
Only the explicit start option can run fresh calculations, in an independently prepared D57 namespace.
The actual, partial historical graphs are never cleaned or overwritten by this program."""
import sys,os,shlex,subprocess as sp,dataclasses,importlib,json,time
from pathlib import Path
SRC=Path(__file__).resolve().parent
STEPS=(
"wameasure:21:0 wabase:3:0 wapilot:4:4:wabase waoptcheck:1:0:wapilot",
"wafit:4:4 wapredict:4:4:wafit walimits:8:0 wanoise:3:0",
"wagrade:2:0 wvverify:2:0 whprop:14:0 wgstart:6:0",
"whfit:4:4 whgrade:4:4:whfit wgstate:3:3 wggrade:2:0:wgstate",
"wdtrial:19:0 wbaxis2:4:4",
"wcfirst:2:2 wcsecond:2:2 wcsum:1:0:wcfirst,wcsecond",
"wcstream:4:0 wcfour:4:4:wcstream wcverify:4:0:wcfour",
"wedata:1:1 wefit:2:2:wedata wegrade:2:2:wefit",
"wfsearch:1:1 wfprice:2:2:wfsearch wfread:2:2:wfprice wfgrade:2:2:wfread",
"wfclock:1:1",
"wiguard:2:2 wiread:2:2:wiguard wigrade:2:2:wiread",
"wlbase:2:2 wlvalid:2:2:wlbase wlprice:2:2:wlvalid wlissue:2:2:wlprice wlgrade:2:2:wlissue",
"wgtrial:18:0",
"wgfinal:1:0 wgaudit:1:0:wgfinal wgrepeat:4:0:wgfinal wmpilot:4:0:wgfinal wmfilter:1:0",
"wjtrial:19:0",
"wkmore:19:0 wkpool:1:0:wkmore",
"wmtrial:18:0",
"wmclock:21:1",
"wncase:12:0 wnrepeat:22:0:wncase",
"wpclock:21:1",
"worecourse:14:0 wqcase:9:0",
"wosensor:8:0 wrexit:5:0 wscross:12:0",
"wtbasis:20:0 wtgrade:3:0:wtbasis",
"wutrial:19:0 wxtrial:5:0",
"wwissue:2:2",
"wwgrade:2:2",
"wwfinal:1:0",
"wykernel:18:0 wyfit:4:4:wykernel",
"wypredict:2:2 wygrade:10:0:wypredict wwbase:2:2",
"wytrial:16:0 wwlook:2:2 wwtest:2:2:wwlook",
"wwcross:2:2 wtroutes:6:0",
"wxclock:21:1",
"wtdual:19:0 ws7prep:2:2 ws7mask:2:2:ws7prep",
"wyagain:18:0 ws7act:2:2 ws7score:2:2:ws7act",
"wjadjoint:1:0 wjfit:2:2:wjadjoint",
"wjlock:2:2 wjmeasure:4:0:wjlock wjcontrol:19:0",
"ws7value:2:2 ws7net:2:2:ws7value wopackets:2:0",
"wofit:4:4 woread:3:3:wofit wograde:1:0:woread",
"wycase:6:0 woservo:19:0",
"ws7clock:1:1",
"wkdesign:17:0 wkfit:4:4:wkdesign",
"wkgrade:3:0 wkcontrol:19:0 wocenter:3:0",
"wocorrect:20:0",
"wkrepeat:20:0",
"woclock:21:1",
"ws7limit:2:2 ws7check:1:1",
"wkcase:4:0 wjparts:5:0 wzpool:4:0")
def order():
    finished=set();commands={}
    for line in STEPS:
        family={}
        for item in line.split():
            g,c,a,*d=item.split(":")
            assert g not in finished and g not in family
            assert 0<int(c)<=25 and 0<=int(a)<=4 and (SRC/("mx_"+g+".py")).exists()
            before=d[0].split(",")if d else []
            family[g]=set(before)|{x for k in before for x in family[k]}
            commands[g]=finished|family[g]
        finished.update(family)
    return commands
def corrected(graph):
    from mx_flow import DIR,run
    mod=importlib.import_module("mx_"+graph);spec=mod.plan()
    assert graph in ("wgtrial","wwgrade")and not (DIR/graph).exists()
    prior=spec["summary"]
    if graph=="wgtrial":
        spec["summary"]=dataclasses.replace(prior,script="wz_replay.py",args=("summary",),
                files=(*prior.files,"mx_wgsummary.py","mx_wgfinal.py","mx_wgtrial.py","wz_replay.py"))
    else:
        spec["summary"]=dataclasses.replace(prior,script="mx_wwfinal.py",args=(),
                files=(*prior.files,"mx_wwgrade.py","mx_wwfinal.py","wz_replay.py"))
    mod.plan=lambda:spec
    run(graph,18 if graph=="wgtrial"else 2,0 if graph=="wgtrial"else 2,False)
def drive():
    from mx_flow import DIR,TOP,verify_graph
    from qx_queue import state
    from wa_follow import wait
    from tempfile import mkstemp
    for i,line in enumerate(STEPS):
        name="fresh%02d"%i
        print("stage",name,line,flush=True)
        if line in ("wgtrial:18:0","wwgrade:2:2"):
            graph=line.split(":")[0]
            fd,s=mkstemp(prefix=graph+".wrapper.",dir=DIR);os.close(fd);s=Path(s)
            p=s.with_name(s.name[:-2]);assert not p.exists()
            s.rename(p)
            cmd=[sys.executable,"-Bu",__file__,"corrected",graph]
            p.write_text(shlex.join(cmd)+"\n")
            with Path(str(p)+".log").open("x")as f:
                q=sp.run(cmd,stdout=f,stderr=sp.STDOUT,cwd=TOP)
            Path(str(p)+".exit").write_text(str(q.returncode)+"\n")
            q.check_returncode();verify_graph(graph,True)
        else:
            sp.run([sys.executable,"-Bu",str(SRC/"wa_pool.py"),"start",name,*line.split()],check=True)
            wait(name)
        for item in line.split():
            assert state(item.split(":")[0])=="done"
def start():
    from mx_flow import DIR,TOP
    from qx_queue import state
    assert os.getcwd()==str(TOP)and os.environ.get("CODEX_HOOK")=="0"
    assert all(state(g)=="absent"for g in order()),"need an unused, prepared RUN"
    for s in ("zsdata","ztfit","zwfit","zxprice","zxtrial","zkstate","zhtrial"):
        if s not in order():assert state(s)=="done",s
    p=DIR/"wzfresh";p.mkdir()
    env=os.pathsep.join(map(str,(DIR.parents[1]/"mj",TOP,TOP/"tools",TOP/"tools/r36",SRC)))
    q=shlex.quote
    cmd="umask 077; source "+q(str(DIR.parents[1]/"env.sh"))+" || exit 1; export CODEX_HOOK=0 PYTHONPATH="+q(env)+"; cd "+q(str(TOP))+" || exit 1; "
    cmd+=shlex.join([sys.executable,"-Bu",__file__,"run"])+" >"+q(str(p/"log"))+" 2>&1; rc=$?; echo $rc >"+q(str(p/"exit"))+"; exit $rc"
    sp.run(["tmux","new-session","-d","-s","as39-wzfresh","bash -c "+q(cmd)],check=True)
if __name__=="__main__":
    assert __debug__
    mode=sys.argv[1]if len(sys.argv)>1 else "plan"
    if mode=="plan":
        print(len(order()),"graphs",len(STEPS),"groups");print("\n".join(STEPS))
    elif mode=="start":start()
    elif mode=="run":drive()
    elif mode=="corrected":corrected(sys.argv[2])
    elif mode=="summary":
        from mx_wgfinal import table
        table.report(Path(os.environ["MX_OUT"]))
    else:raise ValueError(mode)
