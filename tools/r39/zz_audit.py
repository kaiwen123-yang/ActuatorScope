"""Public checks require only Python 3.11+ and this checkout. Private checks require the signed D57 inputs.
Run from repository root. --freeze creates fresh manifests exclusively; it never overwrites a registry.
"""
import sys,os,re,json,hashlib,csv,math
from collections import Counter
from pathlib import Path
TOP=Path(__file__).resolve().parents[2]
SRC=TOP/"tools/r39";REP=TOP/"experiments/r39"
INDEX=REP/"zz_index.csv";STAGE=REP/"zz_receipts.csv";TRAINS=REP/"zz_training.csv";QUEUES=REP/"zz_queues.csv"
VOLUME=REP/"zz_volume.csv"
REG=(INDEX,STAGE,TRAINS,QUEUES,VOLUME)
FAULT={"zkcone":(0,72,73,"NameError: name 'sys'"),"zkcone2":(144,1,0,"NameError: name 'json'"),
       "zlgrade":(6,1,0,"could not be broadcast"),"zpdata":(362,6,1,"abs(move).max()<=.005001"),
       "zqjac":(0,1,0,"not JSON serializable")}
FITS={"zkfit":(18,2400),"zkstate":(12,2200),"zlfit":(18,3000),"zpdecay":(18,3400),
      "zqrisk":(18,2600),"ztfit":(21,2200),"zwfit":(18,2300),"zyfit":(18,2000),"zhfit":(18,2200)}
PILOTS={"ztpilot":(7,600),"zwpilot":(6,750)}
def sha(a):return hashlib.sha256(a).hexdigest()
def load(p):return json.loads(p.read_text(encoding="utf8"))
def show(table):
    with table.open(encoding="utf8",newline="")as h:return list(csv.DictReader(h))
def save(p,rows):
    with p.open("x",encoding="utf8",newline="")as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator="\n")
        w.writeheader();w.writerows(rows)
def canonical(rows):return [{k:str(v)for k,v in q.items()}for q in rows]
def manifest(items):return sha(json.dumps(sorted(items),sort_keys=True).encode())
def programs():
    return sorted(p for p in SRC.glob("*.py")if re.match(r"(?:mx_)?z[a-z]",p.name))
def files():
    return programs()+sorted(p for p in REP.glob("z?_*")if p.suffix in (".md",".csv",".json")and p not in REG)
def describe():
    # Normalize checkout line endings for cross-platform verification.
    rows=[]
    for p in files():
        data=p.read_bytes().replace(b"\r\n",b"\n")
        rows.append(dict(file=p.relative_to(TOP).as_posix(),bytes=len(data),sha256=sha(data)))
    return canonical(rows)
def controlled(partial=False):
    from mx_flow import DIR,digest,verify,summary
    stages=[];fits=[];hashes=set()
    scripts={v.stem[3:]for v in programs()if v.stem.startswith("mx_")}
    folders={p.parent.name for p in DIR.glob("z*/manifest.json")}
    if not partial:assert folders==scripts,(folders-scripts,scripts-folders)
    assert not folders-scripts
    for k in sorted(folders):
        if partial and summary(DIR/k)["state"] not in ("complete","failed"):continue
        g=DIR/k;m=load(g/"manifest.json");s=summary(g)
        wrappers=list(DIR.glob(k+".wrapper.??????.exit"))
        assert len(wrappers)==1 and int(wrappers[0].read_text())==int(k in FAULT)
        assert not s["running"]and s["waiting"]==0 and s["total"]==len(m["spec"])
        if k in FAULT:
            assert s["state"]=="failed"
            assert (s["done"],len(s["failed"]),len(s["blocked"]))==FAULT[k][:3]
        else:assert s["state"]=="complete"and not s["failed"]and not s["blocked"]
        for path,key in m["inputs"].items():assert digest(Path(path))==key,path
        starts=[];ends=[];done=0;filesizes=[];receipts=[];failures=[]
        for node,job in m["spec"].items():
            p=g/node
            if node in s["blocked"]:
                assert not (p/"done.json").exists()
                assert set(job["deps"])&(set(s["failed"])|set(s["blocked"]))
                continue
            if node in s["failed"]:
                assert not (p/"done.json").exists()
                h=sorted(p.glob("run*/exit.json"))[-1];x=load(h)
                assert x["exit"]!=0 and FAULT[k][3]in (h.parent/"log").read_text(errors="replace")
                failures.append((node,digest(h),digest(h.parent/"log")))
            else:
                h=p/"done.json";x=load(h);out=verify(p)
                done+=1;receipts.append((node,digest(h)))
                assert (out/"result.json").is_file()
                for file,(size,key)in x["files"].items():
                    filesizes.append(size)
                    if k not in ("zlgrade","zsdiag"):hashes.add(key)
                if (k in FITS or k in PILOTS)and node!="summary":
                    desc=load(out/"result.json");suite="fit"if k in FITS else "pilot"
                    steps=(FITS|PILOTS)[k][1];assert desc["steps"]==steps
                    fits.append(dict(graph=k,job=node,purpose=suite,steps=steps,receipt=digest(h)))
            assert x==load(p/x["attempt"]/"exit.json")
            assert (p/x["attempt"]/"log").is_file()
            assert Path(x["command"][2]).name==job["script"] and x["command"][3:]==list(map(str,job["args"]))
            assert x["deps"]=={d:digest(g/d/"done.json")for d in job["deps"]}
            starts.append(x["started"]);ends.append(x["ended"])
        assert done==s["done"]and done+len(failures)+len(s["blocked"])==s["total"]
        stages.append(dict(graph=k,state=s["state"],total=s["total"],signed=done,failed=len(failures),blocked=len(s["blocked"]),
             files=len(filesizes),bytes=sum(filesizes),start=min(starts),end=max(ends),
             signed_sha=manifest(receipts),failure_sha=manifest(failures),input_sha=digest(g/"manifest.json")))
    supervisors=[]
    errors={"zkchain_forecast","zkchain_zpmotion","zkchain_zpforecast"}
    for p in sorted(DIR.glob("z*/exit")):
        d=p.parent;rc=int(p.read_text())
        assert rc==int(d.name in errors) and (d/"log").is_file()
        plan=load(d/"plan.json")if (d/"plan.json").exists()else {}
        assert all(k in scripts for k in plan)
        supervisors.append(dict(queue=d.name,exit=rc,stages="|".join(plan),log_sha=digest(d/"log")))
    assert {a["queue"]for a in supervisors if a["exit"]}==errors
    unresolved=[q["file"]for q in describe()if q["file"].endswith((".csv",".json"))and q["sha256"]not in hashes]
    assert not unresolved,unresolved
    return canonical(stages),canonical(fits),canonical(supervisors)
def value(k):return load(REP/(k+".json"))
def rows(k):return show(REP/(k+".csv"))
def public(snapshot=None):
    from zz_counts import volume
    from zz_headroom import compute as headroom
    from zz_replay import names
    entries,stages,training,queues,counts=tuple(show(t)for t in REG)if snapshot is None else snapshot
    assert entries==describe(),"public checksum mismatch"
    assert counts==canonical(volume())
    assert headroom()["earlier_larger"]==95
    n=0
    for t in files():
        if t.suffix==".csv":
            x=show(t);assert x,t
            for r in x:
                assert None not in r and None not in r.values(),t
                assert all(v.lower()not in {"nan","inf","-inf","infinity"}for v in r.values()),t
            n+=len(x)
        if t.suffix==".json":assert load(t),t
        if t.suffix==".py":compile(t.read_bytes(),str(t),"exec")
        if t.suffix==".md":
            for link in re.findall(r"\]\(([^)]+)\)",t.read_text(encoding="utf8")):
                if link.startswith(("https:","#")):continue
                target=(t.parent/link.split("#")[0]).resolve()
                assert target.is_file()or(snapshot is not None and target in REG),(t.name,link)
    assert {r["graph"]for r in stages}=={v.stem[3:]for v in programs()if v.stem.startswith("mx_")}
    assert {r["graph"]for r in stages if r["state"]=="failed"}==set(FAULT)
    assert {r["graph"]for r in stages}-names()=={"zkcone","zlgrade","zqjac","zsdiag"}
    for r in stages:
        assert int(r["total"])==sum(int(r[v])for v in ("signed","failed","blocked"))
        if r["state"]=="failed":assert tuple(int(r[v])for v in ("signed","failed","blocked"))==FAULT[r["graph"]][:3]
    for k,(count,steps)in (FITS|PILOTS).items():
        group=[v for v in training if v["graph"]==k]
        assert len(group)==count and len({v["job"]for v in group})==count and all(int(v["steps"])==steps for v in group)
    for path in REP.glob("z?_*control.csv"):
        table=show(path)
        if "group"not in table[0]:continue
        for a in table:
            if "joint"not in a:continue
            assert 0<=int(a["large"])<=int(a["joint"])<=int(a["task"])<=int(a["n"])
            assert 0<=int(a["over5"])<=int(a["n"])
            if a["group"]!="all":continue
            aux=[r for r in table if r["method"]==a["method"]and r["group"]!="all"]
            for groups in (("fit_family","new_family"),tuple(set(v["group"] for v in aux)-{"fit_family","new_family"})):
                group=[v for v in aux if v["group"]in groups]
                assert len(group)==2,(path.name,groups)
                for k in ("n","task","joint","large","over5"):assert int(a[k])==sum(int(v[k])for v in group),(path,k)
    for q in rows("zb_score_energy"):
        x=lambda k:float(q[k])
        assert math.isclose(x("common_sq")+x("specific_sq"),x("total_sq"),rel_tol=1.e-8,abs_tol=1.e-17)
        assert math.isclose(x("future_floor")**2+x("remaining")**2,x("delta_rms")**2,rel_tol=1.e-8,abs_tol=1.e-17)
    for q in rows("zb_score_attribution"):
        assert abs(sum(float(q[x+"_share"])for x in ("common","delta","cross"))-1.)<1.e-5
    for q in rows("zb_score_cross_control"):
        if q["group"]!="all":continue
        a=next(v for v in rows("zx_test_new_control")if v["method"]=={"both":"ABC","none":"no_cross"}.get(q["method"],"hold")and v["group"]=="all")
        if q["method"]in ("both","none"):
            assert all(a[k]==q[k]for k in ("task","joint","large","over5"))
    assert sum(q["calls"]for q in value("zt_signed_result").values())==600*2*2*121
    assert value("zy_test_result")["checks"]==288 and value("zy_test_result")["max_gap"]<1.e-8
    assert value("zb_score_result")["preserved"]==864 and value("zb_score_result")["max_replay"]<1.e-8
    assert value("zz_all_result")["replayed"]==288
    assert value("zz_all_result")["max_gap"]<1.e-7
    clock=rows("zb_clock_systems")+rows("zz_additional_systems")
    assert len(clock)==len({(r["root"],r["parent"],r["mode"])for r in clock})==288
    for a in rows("zz_all_combined"):
        if a["set"]!="combined":continue
        v=[r for r in clock if r["mode"]==a["mode"]]
        assert len(v)==144
        for k in ("active","ready","task","joint","large","misses","over5","cpu_12","joint_cpu12"):
            assert int(a[k])==sum(int(r[k])for r in v)
    for r in rows("zc_more_all"):
        assert int(r["all10"])<=min(int(r["all8"]),int(r["original"])) and int(r["opportunities"])==8*int(r["n"])
        assert int(r["large_hits"])<=int(r["hits"])<=int(r["opportunities"])
    assert value("zg_delay_result")["checks"]==864 and value("zg_delay_result")["gap"]<1.e-7
    for k in ("zb_limit_result","zb_slide_result"):
        s=value(k)
        assert max(s["max_errors"]if "max_errors"in s else [s["max_primal"],s["max_dual"],s["gap"]])<1.e-5
    assert sum(int(t[k])for t in rows("zh_test_votes")for k in ("hold","wide","reduced","expand","full","balance","shrink","plain","fused","short"))==432*len(rows("zh_test_votes"))
    assert value("zj_pooled_result")["n"]==576 and value("zj_pooled_result")["table_checks"]==96
    for v in rows("zj_pooled_shared"):
        if v["group"]!="all":continue
        sub=[q for q in rows("zj_pooled_shared")if q["method"]==v["method"]and q["group"].isdigit()]
        assert len(sub)==8
        for k in ("n","task","joint","large","over5","first","four","effort"):
            assert int(v[k])==sum(int(q[k])for q in sub)
    for q in rows("zj_noise_repeated"):
        assert int(q["full10"])<=min(int(q["original"]),int(q["full8"]))
        assert int(q["events"])==8*int(q["n"])
        assert int(q["large"])<=int(q["joint"])<=int(q["task"])<=int(q["events"])
    # Validate paired replays and the denominators in the two final development cohorts.
    j=value("zj_noise_result")
    assert j["logical"]==(j["n"]*j["new_draws"]+j["selected"]*(j["total_selected_draws"]-j["new_draws"]))*6*10
    for q in rows("zj_noise_repeated"):
        if q["group"]!="all":continue
        for a,b in (("fit_family","new_family"),("j31","j32")):
            subset=[v for v in rows("zj_noise_repeated")if v["arm"]==q["arm"]and v["group"]in (a,b)]
            assert len(subset)==2
            for key in ("n","events","original","joint","full8","full10","at_least6","task","high","high_any","large","large8"):
                assert int(q[key])==sum(int(r[key])for r in subset)
        prev=next(v for v in rows("zj_policy_switch_control")if v["method"]==q["arm"]and v["group"]=="all")
        assert q["original"]==prev["joint"]
    for q in rows("zj_noise_additional"):
        assert int(q["n"])==j["total_selected_draws"]>=int(q["task"])>=int(q["joint"])>=int(q["large"])>=0
    j=value("zj_risk_result")
    assert j["n"]==144 and j["max_score_gap"]<1.e-5 and sum(j["chosen_rms"])==3*j["n"]
    ctr={a["method"]:a for a in rows("zj_risk_risk_control")if a["group"]=="all"}
    assert j["logical"]==12*j["n"]*len(ctr) and j["calls"]<=j["logical"]
    for a in rows("zj_risk_activity"):
        assert int(a["histories"])==j["n"]*3
        assert int(a["changed"])>=max(int(a[f])for f in ("new_burden","target_recovered","any_parent"))
        assert int(ctr[a["method"]]["joint"])-int(ctr["fraction"]["joint"])==int(a["recovered"])-int(a["lost"])
        if a["method"]=="certified":assert int(a["changed"])<=j["accepted"]
    for a in rows("zj_risk_predicted"):
        assert int(a["top1"])<=int(a["top3"])<=int(a["histories"])
    for q in rows("zj_speed_timing"):
        data=[v for v in rows("zj_speed_monitor")if v["panel"]==q["group"]]
        assert len(data)==int(q["n"])
        assert all(int(q[k])==sum(int(v[k])for v in data)for k in ("early_ready","active","misses","joint","large","retained"))
    assert value("zj_speed_result")["gap"]<1.e-7
    assert sum(int(q["steps"])for q in training if q["purpose"]=="fit")==sum(i*n for i,n in FITS.values())
    print(json.dumps(dict(graphs=len(stages),sample_counter=sum(int(q["executions"])for q in counts),complete=sum(v["state"]=="complete"for v in stages),
        signed=sum(int(r["signed"])for r in stages),failed=sum(int(r["failed"])for r in stages),
        blocked=sum(int(r["blocked"])for r in stages),controlled_files=sum(int(r["files"])for r in stages),
        supervisors=len(queues),public_entries=len(entries),table_rows=n,
        training_runs=sum(v["purpose"]=="fit"for v in training),training_steps=sum(int(v["steps"])for v in training if v["purpose"]=="fit"),
        pilot_runs=sum(v["purpose"]=="pilot"for v in training),pilot_steps=sum(int(v["steps"])for v in training if v["purpose"]=="pilot"))))
if __name__=="__main__":
    assert __debug__ and sys.argv[1:]in ([],["--private"],["--freeze"],["--completed"])
    if sys.argv[1:]==["--completed"]:
        print("completed only",*[len(v)for v in controlled(True)])
        sys.exit(0)
    if len(sys.argv)>1:
        stages,fits,queues=controlled()
        if sys.argv[1]=="--freeze":
            assert not any(t.exists()for t in REG)
            from zz_counts import volume
            counts=canonical(volume())
            snap=(describe(),stages,fits,queues,counts)
            public(snap)
            for p,q in zip(REG,snap):save(p,q)
        else:assert (stages,fits,queues)==tuple(show(t)for t in REG[1:4])
    public()
