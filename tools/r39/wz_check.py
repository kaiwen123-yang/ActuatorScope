"""Read-only validation of published W evidence. The --freeze release path is exclusive and requires D57.
Usage from the repository root: python -B tools/r39/wz_check.py [--private|--completed|--freeze].
"""
import os,re,csv,sys,hashlib,json,math
from pathlib import Path
from collections import Counter
from wz_replay import order
from zz_audit import sha,show,save,manifest,canonical,TOP,REP,SRC,load
REG=tuple(REP/("wz_"+n+".csv")for n in ("index","stages","training","queues"))
FAULT={"wbaxis":(0,16,1,"name 'sys' is not defined"),"wgtrial":(288,1,0,"could not be broadcast"),
       "wgsummary":(0,1,0,"name 'ROOTS' is not defined"),"wtresponse":(139,11,1,"AssertionError"),
       "wwgrade":(8,1,0,"AssertionError")}
FITS={"wafit":(18,3000),"wapilot":(6,750),"wefit":(18,2600),"wgstate":(12,2400),"whfit":(18,2800),"wyfit":(24,2400),"wjfit":(21,960),"wofit":(18,2100),"wkfit":(18,1800)}
BROKEN={"wachain_axis","wachain_ramp","wachain_rampsum","wajoin_ramp","wachain_anchors","wachain_countbrake","wajoin_netbrake"}
def programs():
    return sorted(x for x in SRC.glob("*")if x.suffix in (".cu",".py")and re.match(r"(mx_)?w[a-z]",x.name)
         and x.name not in ("mx_wave.py","wholearm39.py"))
def outputs():
    return sorted(x for x in (*REP.glob("w?_*"),*REP.glob("ws7_*"))if x.suffix in (".csv",".json",".md",".svg")and x not in REG)
def files():return programs()+outputs()
def describe():
    data=[]
    for t in files():
        b=t.read_bytes().replace(b"\r\n",b"\n")
        data.append(dict(path=t.relative_to(TOP).as_posix(),size=len(b),sha256=sha(b)))
    return canonical(data)
def names():
    return {k.stem[3:]for k in programs()if k.name.startswith("mx_")}
def report(k):return load(REP/(k+".json"))
def table(k):return show(REP/(k+".csv"))
def match(k,**kwargs):
    q=[r for r in table(k)if all(r[n]==str(v)for n,v in kwargs.items())]
    assert len(q)==1,(k,kwargs,len(q))
    return q[0]
def counts(rows,key):return sum(int(a[key])for a in rows)
def hashref(p):
    return sha(p.read_bytes())if p.exists()else ""
def controlled(partial=False):
    from mx_flow import DIR,summary,verify,digest
    schedule=order();known=names()
    folders={t.parent.name for t in DIR.glob("w*/manifest.json")if t.parent.name!="wave"}
    if not partial:assert folders==known,(folders-known,known-folders)
    assert not folders-known
    stages=[];trained=[];signed=set()
    for g in sorted(folders):
        parent=DIR/g;v=summary(parent)
        if partial and v["state"]not in ("complete","failed"):continue
        wrappers=list(DIR.glob(g+".wrapper.??????.exit"))
        if partial and (not wrappers or not wrappers[0].stat().st_size):continue
        assert len(wrappers)==1 and int(wrappers[0].read_text())==int(g in FAULT),g
        record=parent/"manifest.json";m=load(record)
        assert not v["running"]and v["waiting"]==0 and v["total"]==len(m["spec"])
        if g in FAULT:
            assert v["state"]=="failed"and(v["done"],len(v["failed"]),len(v["blocked"]))==FAULT[g][:3],g
        else:assert v["state"]=="complete"and not v["failed"]and not v["blocked"],g
        deps=set()
        for path,key in m["inputs"].items():
            p=Path(path)
            assert digest(p)==key,(g,p.name)
            if p.is_relative_to(DIR)and p.relative_to(DIR).parts[0]in known:
                deps.add(p.relative_to(DIR).parts[0])
        if g in schedule:assert deps<=schedule[g],(g,deps-schedule[g])
        outputs1=[];errors=[];sizes=[];starts=[];ends=[]
        for node,job in m["spec"].items():
            p=parent/node
            if node in v["blocked"]:
                assert set(job["deps"])&(set(v["failed"])|set(v["blocked"]))
                assert not (p/"done.json").exists()
                continue
            if node in v["failed"]:
                assert not (p/"done.json").exists()
                h=sorted(p.glob("run*/exit.json"))[-1];x=load(h)
                assert x["exit"]and FAULT[g][-1]in(h.parent/"log").read_text(errors="replace")
                errors.append((node,digest(h),digest(h.parent/"log")))
            else:
                h=p/"done.json";x=load(h);ready=verify(p)
                assert (ready/"result.json").exists()
                outputs1.append((node,digest(h)))
                for size,key in x["files"].values():
                    sizes.append(size)
                    if g!="wcstream":signed.add(key)
                if g in FITS and node!="summary":
                    t=load(ready/"result.json")
                    assert check_fit(g,t,ready)
                    trained.append(dict(graph=g,task=node,stage="pilot"if g=="wapilot"else"fit",steps=t["steps"],
                            receipt=digest(h)))
            assert load(p/x["attempt"]/"exit.json")==x
            assert (p/x["attempt"]/"log").is_file()
            assert Path(x["command"][2]).name==job["script"]and x["command"][3:]==list(map(str,job["args"]))
            assert x["deps"]=={key:digest(parent/key/"done.json")for key in job["deps"]}
            starts.append(x["started"]);ends.append(x["ended"])
        assert len(outputs1)==v["done"]and len(outputs1)+len(errors)+len(v["blocked"])==v["total"]
        stages.append(dict(graph=g,state=v["state"],usage="superseded"if g=="wcstream"else
            ("partial"if g in ("wgtrial","wwgrade")else"excluded")if g in FAULT else "signed",
            total=v["total"],signed=v["done"],failed=len(errors),blocked=len(v["blocked"]),outputs=len(sizes),
            bytes=sum(sizes),start=min(starts),end=max(ends),requires="|".join(sorted(deps)),input_sha=digest(record),
            receipts_sha=manifest(outputs1),errors_sha=manifest(errors)))
    queues=[]
    for p in sorted(DIR.iterdir()):
        if not p.name.startswith(("wachain_","wajoin_"))and p.name not in ("wafit_gate","wfconfirm"):continue
        done=p/"exit"
        if partial and (not done.is_file()or not done.stat().st_size):continue
        code=int(done.read_text());assert code==int(p.name in BROKEN),p.name
        plan=p/"plan.json"if (p/"plan.json").exists()else p/"inputs.json"
        r=load(plan)
        if p.name.startswith("wachain_"):assert set(r)<=known
        if "commands"in r:
            for f,t in r["inputs"].items():assert digest(SRC/f)==t,(p.name,f)
        queues.append(dict(queue=p.name,exit=code,graphs="|".join(r)if p.name.startswith("wachain_")else "",
                  log=digest(p/"log"),plan=digest(plan)))
    if not partial:
        assert {r["queue"]for r in queues if r["exit"]}==BROKEN
        called=Counter(g for r in queues for g in r["graphs"].split("|")if g)
        assert set(called)==known and set(called.values())=={1},called
        stale=[f.name for f in outputs()if f.suffix in (".csv",".json")and digest(f)not in signed]
        assert not stale,stale
    return canonical(stages),canonical(trained),canonical(queues)
def check_fit(g,t,p):
    return t["steps"]==FITS[g][1]and any((p/f).exists()for f in ("loss.npz","trace.npz"))
def check_files(snapshot):
    n=0
    for p in files():
        if p.suffix==".py":compile(p.read_bytes(),str(p),"exec")
        if p.suffix==".md":
            for link in re.findall(r"\]\(([^)]+)\)",p.read_text(encoding="utf8")):
                if link.startswith(("https:","#")):continue
                target=(p.parent/link.split("#")[0]).resolve()
                assert target.is_file()or(snapshot and target in REG),(p.name,link)
        elif p.suffix==".json":assert load(p)
        elif p.suffix==".csv":
            v=show(p);n+=len(v);assert v
            for a in v:
                assert None not in a and None not in a.values(),p
                assert all(b.lower()not in ("nan","inf","-inf","infinity")for b in a.values()),p
    return n
def extra_tests():
    # The time shift modifies the available controls, not the number of hypotheses inside a control result.
    for v in table("wx_live_timing"):
        q=[r for r in table("wx_live_details")if r["group"]==v["group"]and r["method"]==v["method"]]
        assert len(q)==int(v["n"])
        for f in ("misses","first_ready","second_ready","proposed","applied","joint","large","issued","also12"):
            assert counts(q,f)==int(v[f])
    q=report("wx_live_result")
    assert 64*q["measurements"]==q["ticks"]==7168 and q["maxgap"]<1.e-8
    for k in ("wu_test_result","wx_test_result","wy_live_result","wt_loop_result"):
        a=report(k)
        assert a["n"]==144 and 0<a["calls"]<=a["logical"]
    for q in table("wy_repeat_methods"):
        assert int(q["all10"])<=min(int(q["nominal"]),int(q["all8"]))
        assert int(q["large10"])<=int(q["all10"])and int(q["large10"])<=int(q["large12"])
        assert math.isclose(float(q["full_rate"])*8*int(q["n"]),int(q["opportunities"]),abs_tol=1.e-8)
        if q["group"]=="all":
            a=match("wy_live_integrated_control",group="all",method=q["method"])
            assert q["nominal"]==a["joint"]and q["task12"]==a["task"]
    assert report("wy_repeat_result")["gap"]<1.e-8
    for q in table("wy_repeat_cases"):
        assert int(q["large"])<=int(q["complete"])<=int(q["task"])<=int(q["draws"])
    for k in ("wt_anchor_result","wt_grade_result"):
        q=report(k);assert q["n"]==600 and q["chain"]<1.e-6
    assert report("wt_anchor_result")["trajectories"]==4800 and report("wt_grade_result")["labels"]==3744
    for k in ("wy_fit_result","wo_fit_result","wj_bc_result"):
        v=report(k)
        assert (v["runs"],v["steps"])in ((24,57600),(18,37800),(21,20160))
    for v in table("wy_test_power"):
        assert math.isclose(float(v["total"]),sum(float(v[k])for k in ("wire","residual","interaction")),rel_tol=1.e-8,abs_tol=1.e-9)
    assert report("wy_test_result")["closure"]<1.e-8 and report("wy_tape_result")["chain"]<1.e-7
    for v in table("wj_qp_adjoint"):
        assert int(v["fixed"])<=int(v["valid"])<=int(v["n"])
    assert counts(table("wj_qp_adjoint"),"fixed")==report("wj_qp_result")["comparisons"]
    assert report("wj_bc_result")["projections"]==21*960*24
    assert report("wj_common_result")["choices"]==168*2*7
    assert report("wo_state_result")["ticks"]==72*8*64 and report("wo_fit_result")["instant"]==0.
    assert report("wo_direction_result")["programs"]==24 and report("wo_test_result")["oracle"]
    assert report("ws_test_result")["physical"]==report("ws_test_result")["virtual"]==5820
    assert report("ws_phase_result")["max_slide_change"]<1.e-8
    for r in table("ws_test_orientation"):
        if r["method"]=="AAA":assert abs(float(r["cosine"])-1.)<1.e-9
    for name in ("ww_test","ww_new"):
        v=report(name+"_result")
        assert v["n"]==2048 and v["actions"]==2048*32*8*v["methods"]and v["closure"]<1.e-9
        for a in table(name+"_effects"):
            assert math.isclose(float(a["net_mrad"]),float(a["information_mrad"])-float(a["price_mrad"]),abs_tol=1.e-10)
    for name in ("ww_test_control","ww_new_control","ws7_score_control"):
        q=table(name)
        for a in q:
            assert int(a["joint"])<=min(int(a["track"]),int(a["within"]))<=int(a["n"])
            if a["root"]!="all":continue
            z=[b for b in q if b["method"]==a["method"]and b["group"]==a["group"]and b["root"]!="all"
                   and b.get("scope")==a.get("scope")]
            assert len(z)==2
            for k in ("joint","track","within","burden","over5"):assert counts(z,k)==int(a[k])
    assert report("ww_source_result")["score_gap"]==0.
    assert report("ws7_score_result")["old_gap"]==0. and report("ws7_source_result")["gap"]==0.
    for q in table("ws7_source_effects"):
        if q["packet"]=="5"and q["contrast"]=="A-N":
            assert int(q["changed"])==0 and abs(float(q["net_mrad"]))<1.e-10
        if q["packet"]=="7"and q["contrast"]=="A-D"and q["stage"]=="stop":
            r=match("ws7_score_contrast",scope=q["scope"],group=q["group"],model=q["model"],comparison="active",metric="gain_mrad")
            assert abs(float(r["delta"])-float(q["net_mrad"]))<1.e-10
    for q in table("ws7_mask_retained"):
        assert int(q["old"])<=int(q["additional1149"])<=int(q["initial"]) and float(q["gap"])<1.e-9
    for q in table("ww_source_actions"):assert max(int(q[k])for k in ("changed_A","changed_D"))<=int(q["total"])
def recent():
    for tag in ("wj_live_policy_control","wo_feedback_servo_control","wo_center_center_control","wk_hull_finite_control"):
        rows=table(tag)
        for v in rows:
            n=int(v["n"])
            assert 0<=int(v["large"])<=int(v["joint"])<=min(int(v["task"]),int(v["effort"]))<=n
            if v["group"]!="all":continue
            base=[q for q in rows if q["method"]==v["method"]and q["group"]!="all"]
            for f in (False,True):
                choose=[q for q in base if (q["group"]in ("new_family","fit_family"))==f]
                assert len(choose)==2 and counts(choose,"n")==n==144
                for k in ("joint","task","large","effort","over5"):assert counts(choose,k)==int(v[k])
    for name,k in (("wj_live_result","methods"),("wk_hull_result","methods"),("wo_center_result","methods")):
        q=report(name);assert q["n"]==144 and 0<q["calls"]<=q[k]*144*12+144*12
    assert report("wo_center_result")["zero_gap"]==0. and report("wo_feedback_result")["gap"]<1.e-8
    assert report("wo_feedback_result")["simulations"]==144*12*18
    assert report("wk_training_result")["steps"]==18*1800
    assert report("wk_data_result")["total"]==432*3*16
    assert report("wk_data_result")["unique"]==counts(table("wk_data_groups"),"unique")
    for name in ("wk_replay_methods","wy_repeat_methods"):
        for a in table(name):
            assert int(a["all10"])<=min(int(a["nominal"]),int(a["all8"])) and int(a["large10"])<=int(a["all10"])
            assert 0<=int(a["opportunities"])<=int(a["n"])*8
            assert math.isclose(float(a["full_rate"])*8*int(a["n"]),int(a["opportunities"]),abs_tol=1.e-8)
    for row in table("wk_edge_summary"):
        v=[z for z in table("wk_edge_details")if all(z[k]==row[k]for k in ("method","group"))]
        assert int(row["n"])==len(v)
        for k in ("task","complete","large"):assert int(row[k])==counts(v,k)
    assert report("wy_cause_result")["locked_gap"]<1.e-8
    assert len(table("wy_cause_stress"))==5*20*10
    assert report("wj_split_result")["gap"]<1.e-8
    for v in table("wj_split_energy"):
        whole=float(v["total"]);part=float(v["common"])
        assert math.isclose(whole,part+float(v["specific"]),abs_tol=1.e-12)
        assert math.isclose(part/whole,float(v["share"]),rel_tol=1.e-9)
    for v in table("wj_split_effects"):
        assert math.isclose(float(v["any_sign"]),float(v["miss"])+float(v["false"]),abs_tol=1.e-9)
        if v["intervention"]=="both_true":assert float(v["any_sign"])==0.
    for v in table("ws7_upper_bounds"):
        assert counts([v],"uncertain")+int(v["resolved"])==int(v["contested"])
        assert int(v["switch"])<=int(v["contested"])<=int(v["many"])<=int(v["decisions"])
        assert 0<=float(v["upper_mrad"])<=float(v["without_tv_mrad"])+1.e-10
        assert math.isclose(float(v["total_energy"]),float(v["common_energy"])+float(v["within"]),rel_tol=1.e-10,abs_tol=1.e-9)
    assert report("ws7_proof_result")["max_excess"]<1.e-8
    q=report("ws7_cpu_result")
    assert q["rows"]==len(table("ws7_cpu_record")) and q["checks"]==3*q["rows"]
    for k in ("wj","wo","wk"):
        q=report({"wj":"wj_bc_result","wo":"wo_fit_result","wk":"wk_training_result"}[k])
        assert q["sibling"]<1.e-5
    v=report("wz_full_result")
    assert v["n"]==1296 and v["checks"]==136 and v["max_gap"]<1.e-8
    for q in table("wz_full_common"):
        if q["group"]!="all":continue
        v=match("wz_full_paired",group="all",method=q["comparison"],metric="joint")
        ids=set(v["panels"].split("|"))
        t=[r for r in table("wz_full_panels")if r["panel"]in ids and r["method"]==q["method"]and r["root"]=="all"]
        assert len(t)==len(ids)
        for key in ("joint","task","over5","n","large","effort"):assert int(q[key])==counts(t,key)
    a=table("wz_full_limiting")
    for v in a:
        assert int(v["joint"])+int(v["one"])+int(v["multiple"])==int(v["task"])
        assert int(v["single"])<=int(v["affected"])<=int(v["task"])
        if v["channel"]=="Irms"and v["axis"]=="1":
            assert counts([r for r in a if r["group"]==v["group"]and r["method"]==v["method"]],"single")==int(v["one"])
def final_tests():
    # The same-history counterfactual accounting must reproduce the held full-window signs.
    q=report("wk_hull_result")
    assert q["n"]==144 and q["methods"]==35 and q["logical"]==144*12*35
    for v in table("wk_hull_sources"):
        assert 0<=int(v["movement"])<=int(v["taken"])<=int(v["histories"])
        assert sum(int(v[t]) for t in ("short","previous","wy","slope","common","average","member1","member2","member3"))<=432
    for v in table("wk_replay_methods"):
        if v["group"]!="all":continue
        r=match("wk_hull_finite_control",group="all",method=v["method"])
        assert v["nominal"]==r["joint"] and v["task12"]==r["task"]and v["high12"]==r["over5"]
    assert report("wk_replay_result")["gap"]<1.e-8 and report("wk_edge_result")["gap"]<1.e-8
    details=table("wo_clock_details");m=report("wo_clock_result")
    assert m["replay"]<1.e-8 and m["runs"]==len(details) and len(details)==216 and m["ticks"]==216*64
    for v in table("wo_clock_clock"):
        sub=[a for a in details if v["method"]==a["method"]]
        assert len(sub)==int(v["n"])==72 and len({(a["root"],a["parent"])for a in sub})==72
        for name in ("misses","proposed","ready","used","correction","task","joint","large","own_joint","also12"):
            assert counts(sub,name)==int(v[name])
        for a in sub:
            assert int(a["also12"])<=int(a["own_joint"])<=int(a["joint"])<=int(a["task"])<=1
            assert int(a["correction"])<=int(a["used"])<=int(a["ready"])
    assert m["misses"]==counts(details,"misses")
def metric_tests():
    final_tests()
    recent()
    extra_tests()
    for k in ("wd_actual_field_control","wg_test_ramp_control","wj_test_joint_control","wm_review_explore_control","wm_test_joint_control",
        "wu_test_wire_control","wx_test_joint_control","wx_test_shift_control","wy_live_integrated_control","wt_loop_correction_control"):
        data=table(k)
        for q in data:
            assert 0<=int(q["large"])<=int(q["joint"])<=int(q["task"])<=int(q["n"])
            assert int(q["joint"])<=int(q["effort"])<=int(q["n"])
            if q["group"]!="all":continue
            a=[v for v in data if v["method"]==q["method"]and v["group"]!="all"]
            assert len(a)==4
            for flag in (True,False):
                s=[r for r in a if (r["group"]in ("fit_family","new_family"))==flag]
                assert len(s)==2
                for h in ("n","task","joint","large","over5","effort"):assert counts(s,h)==int(q[h]),(k,h)
    q=report("wa_all_result")
    assert q["calls"]==counts(table("wa_all_measure"),"calls")==453024 and q["checks"]==1872
    assert q["gap"]==0 and q["n"]==600
    for v in table("wa_new_decomposition"):
        assert math.isclose(sum(float(v[k+"_frac"])for k in ("mean","law","noise","interaction")),1.,abs_tol=1.e-9)
    for v in table("wa_new_paired"):
        assert math.isclose((float(v["paired"])/float(v["independent"]))**2,float(v["ratio"]),rel_tol=2.e-8)
    for v in table("wa_dependence_quality"):
        assert abs(float(v["descent"])-(36.*float(v["within_axis"])+240.*float(v["across_axis"]))/276.)<1.e-9
    for code in ("wa_verify","wh_grade"):
        k=code+("_scores"if code=="wa_verify"else"_distribution")
        name="joint"if code=="wa_verify"else"aligned"
        for r in table(k):
            if r["method"]!="shuffled":continue
            ref=match(k,part=r["part"],group=r["group"],method=name)
            for col in ("individual","force","peak","channel_brier","projection_all"):
                assert abs(float(ref[col])-float(r[col]))<1.e-8,(k,col)
    assert report("wa_feasible_result")["lp"]==3696
    assert report("wb_axis_result")["calls"]==4096*1001*49*2*2
    assert report("wc_fixed_result")["branches"]==4096*7007*49*2*2
    assert report("wc_recovery_result")["replaced"]==report("wc_fixed_result")["counterfactuals"]==336
    assert report("wc_recovery_result")["checks"]==4096*10
    assert report("wc_check_result")["simulations"]==4096*13*5
    for k in ("wb_axis_expected","wc_fixed_scores"):
        for v in table(k):
            assert math.isclose(float(v["delta"]),float(v["extra"])-float(v["paid"]),abs_tol=1.e-9)
            if v["packets"]=="0":assert abs(float(v["delta"]))<1.e-10
            if v["method"]=="own":assert float(v["delta"])<1.01e-7
    for k in ("wf_actual_price","wl_new_decomposition"):
        for v in table(k):
            key="extra"
            paid="preparation"if k.startswith("wf")else"paid"
            net="net"if k.startswith("wf")else"value"
            assert abs(float(v[net])-float(v[key])+float(v[paid]))<1.e-9
    for k,field,root in (("wf_actual_outcomes","group","root"),("wi_test_results","part","group"),("wl_new_control","group","root")):
        label="policy"if field=="part"else"method"
        for r in table(k):
            assert int(r["joint"])<=min(int(r[v])for v in ("track","within","n"))
            if r[root]!="all":continue
            parts=[q for q in table(k)if q[field]==r[field]and q[label]==r[label]and q[root]!="all"]
            assert len(parts)==2
            for v in ("joint","n","within","over5","burden"):assert counts(parts,v)==int(r[v])
    assert report("wf_actual_result")["decisions"]==4096*39*8*20
    assert report("wi_test_result")["maxerr"]<1.e-7
    assert report("wl_new_result")["actions"]==2048*21*32*8
    assert report("wl_new_result")["exact_checks"]==64
    x=list(map(int,report("wl_screen_result")["retained"]))
    assert x==sorted(x,reverse=True) and x[0]==report("wl_menu_result")["kept"]
    assert report("wg_audit_result")["max_dose_error"]<1.e-10
    assert report("wg_test_result")["checks"]==288 and report("wg_test_result")["gap"]<1.e-7
    for k in ("wd_actual_result","wg_test_result","wm_test_result"):
        v=report(k);assert v["calls"]<=v["logical"] and v["n"]==144
    assert report("wj_test_result")["max_marginal_error"]<1.e-9
    for v in table("wm_again_repeat"):
        assert int(v["large"])<=int(v["joint"])<=int(v["task"])<=64
    q=report("wk_combined_result")
    assert q["n"]==432 and q["conditions"]==3456 and q["gap"]<1.e-8 and q["movement_gap"]<1.e-8
    source=table("wk_combined_results")
    for a in source:
        assert int(a["all10"])<=min(int(a["all8"]),int(a["nominal"]))<=int(a["n"])
        if a["group"]!="all":continue
        parts=[r for r in source if r["method"]==a["method"]and len(r["group"])==7 and r["group"].isdigit()]
        assert len(parts)==6
        for k in ("n","task12","nominal","large12","high12","events","opportunities","all8","all10","high8"):
            assert int(a[k])==counts(parts,k)
    for k,alias in (("wd_actual_field_control","joint"),("wg_test_ramp_control","hold_risk"),("wj_test_joint_control","previous")):
        v=match(k,group="all",method=alias)
        group={"wd":"422","wg":"425","wj":"426"}[k[:2]]
        r=match("wk_combined_results",group=group,method="field")
        for a,b in (("joint","nominal"),("task","task12"),("large","large12"),("over5","high12")):assert v[a]==r[b]
    clocks=[]
    for phase in ("wm_live","wp_live"):
        q=report(phase+"_result")
        details=table(phase+"_details")
        clocks.append([(v["root"],v["parent"],v["method"],v["rank"],v["group"])for v in details])
        assert q["replays"]==len(details) and q["maxgap"]<1.e-7
        assert q["ticks"]==q["replays"]*64 and q["misses"]==counts(details,"misses")
        for row in table(phase+"_timing"):
            parts=[a for a in details if a["group"]==row["group"]and a["method"]==row["method"]]
            assert int(row["n"])==len(parts)
            for k in ("first_ready","second_ready","issued","joint","large","over5","misses","also12"):
                assert int(row[k])==counts(parts,k)
    assert clocks[0]==clocks[1]
    q=report("wn_trial_result")
    assert q["selected"]==9 and q["acted"]==21 and q["gap"]<1.e-8
    for a in table("wn_trial_increments"):
        assert abs(float(a["initial"])+float(a["late"])-float(a["final"]))<1.e-10
    for a in table("wn_repeat_summary"):
        assert int(a["events"])==int(a["n"])*int(a["draws"])==288
        assert 0<=int(a["large"])<=int(a["complete"])<=288
def public(snapshot=None):
    entries,stages,training,queues=[show(p)for p in REG]if snapshot is None else snapshot
    assert entries==describe(),"public file manifest mismatch"
    assert names()=={v["graph"]for v in stages}
    assert names()-set(order())=={"wbaxis","wgsummary","wtresponse"}
    assert {t["graph"]for t in stages if t["state"]=="failed"}==set(FAULT)
    assert {v["queue"]for v in queues if int(v["exit"])}==BROKEN
    for v in stages:
        assert int(v["total"])==sum(int(v[k])for k in ("signed","failed","blocked"))
        if v["graph"]in FAULT:assert tuple(int(v[k])for k in ("signed","failed","blocked"))==FAULT[v["graph"]][:3]
    for k,(n,u)in FITS.items():
        q=[v for v in training if v["graph"]==k]
        assert len(q)==n and len({v["task"]for v in q})==n and counts(q,"steps")==n*u
    n=check_files(snapshot is not None)
    metric_tests()
    print(json.dumps(dict(graphs=len(stages),success=sum(z["state"]=="complete"for z in stages),
       **{k:counts(stages,k)for k in ("total","signed","failed","blocked","outputs","bytes")},
       files=len(entries),rows=n,runs=len(training),steps=counts(training,"steps"),queues=len(queues))))
def main(mode):
    if mode=="--completed":
        x=controlled(True);print(json.dumps([len(q)for q in x]));return
    if mode in ("--private","--freeze"):
        x=controlled()
        if mode=="--freeze":
            assert not any(k.exists()for k in REG)
            snapshot=(describe(),*x)
            public(snapshot)
            for p,t in zip(REG,snapshot):save(p,t)
        else:assert x==tuple(show(v)for v in REG[1:])
    public()
if __name__=="__main__":
    assert __debug__ and sys.argv[1:]in ([],["--completed"],["--freeze"],["--private"])
    main(sys.argv[1]if len(sys.argv)>1 else "")
