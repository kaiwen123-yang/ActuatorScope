"""Audit U publications. Public verification uses Python standard library only."""
import sys,json,math,csv,re,hashlib,subprocess
from pathlib import Path
from collections import Counter
from uz_replay import order
ROOT=Path(__file__).resolve().parents[2]
SRC=ROOT/"tools/r39"
REP=ROOT/"experiments/r39"
REG=[REP/("uz_"+n+".csv")for n in ("index","graphs","queues")]
def read(p):
    with p.open(encoding="utf8",newline="")as h:return list(csv.DictReader(h))
def save(p,rows):
    with p.open("x",encoding="utf8",newline="")as h:
        f=csv.DictWriter(h,fieldnames=list(rows[0]),lineterminator="\n")
        f.writeheader();f.writerows(rows)
def table(name):return read(REP/(name+".csv"))
def load(p):return json.loads(p.read_text(encoding="utf8"))
def scalar(name):return load(REP/(name+".json"))
def take(rows,**kw):
    a=[t for t in rows if all(t[k]==str(v)for k,v in kw.items())]
    assert len(a)==1,(kw,len(a))
    return a[0]
def same(a,b,tol=1.e-9):
    assert math.isclose(float(a),float(b),abs_tol=tol,rel_tol=tol),(a,b)
def sha(b):return hashlib.sha256(b).hexdigest()
def files():
    scripts=sorted([*SRC.glob("u?_*.py"),*(p for p in SRC.glob("mx_u*.py"))])
    results=sorted(p for p in REP.glob("u*_*")if re.match(r"u[a-z]2?_",p.name)and p not in REG and p.suffix in (".md",".csv",".svg",".json"))
    return scripts+results
def index():
    rows=[]
    for p in files():
        b=p.read_bytes().replace(b"\r\n",b"\n")
        rows.append(dict(path=p.relative_to(ROOT).as_posix(),bytes=str(len(b)),sha=sha(b)))
    return rows
def structure(freeze):
    total=0
    for p in files():
        if p.suffix==".py":compile(p.read_bytes(),str(p),"exec")
        if p.suffix==".md":
            for link in re.findall(r"\]\(([^)]+)\)",p.read_text(encoding="utf8")):
                if link.startswith(("https:","#")):continue
                q=(p.parent/link.split("#")[0]).resolve()
                assert q.is_file()or(freeze and q in REG),(p,link)
        if p.suffix==".json":assert load(p)
        if p.suffix==".csv":
            rows=read(p);assert rows
            for a in rows:
                assert None not in a and all(v is not None and v.lower()not in ("nan","inf","-inf")for v in a.values()),p
            total+=len(rows)
        if p.suffix==".svg":
            import xml.etree.ElementTree as et
            assert not any(t.tag.endswith(("script","image","foreignObject"))for t in et.parse(p).iter())
    return total
def controlled(partial=False):
    from mx_flow import DIR,verify,summary,digest
    from uc_queue import location
    allgraphs=order();signed=set();graphs=[];queues=[];invoked=[]
    dirs={p.parent.name for p in DIR.glob("u*/manifest.json")}
    if not partial:assert (set(allgraphs)|{"urall","uyclock"})==dirs
    if "uyclock" in dirs:
        p=DIR/"uyclock"
        assert summary(p)["state"]=="failed"and summary(p)["done"]==0
        assert "plan() takes 0 positional arguments but 5 were given" in (p/"clock/run001/log").read_text()
        assert not (p/"clock/done.json").exists()and int((DIR/"ucqueue_support"/"exit").read_text())==1
        for path,val in load(p/"manifest.json")["inputs"].items():assert digest(Path(path))==val
        dirs.remove("uyclock")
    if "urall" in dirs:
        p=DIR/"urall";s=summary(p)
        assert s["state"]=="failed"and len(s["failed"])==5 and s["done"]==139 and s["blocked"]==["summary"]
        assert int((DIR/"ucqueue_ceiling"/"exit").read_text())==1
        for key in s["failed"]:
            assert "np.array_equal(z[:5],old[:5])" in (p/key/"run001"/"log").read_text()
            assert load(p/key/"run001"/"exit.json")["exit"]!=0 and not(p/key/"done.json").exists()
        for node in p.glob("*/done.json"):verify(node.parent)
        assert len(list(p.glob("*/done.json")))==139
        for path,val in load(p/"manifest.json")["inputs"].items():assert digest(Path(path))==val
        dirs.remove("urall")
    for name in sorted(dirs):
        p=DIR/name;x=summary(p);status=list(DIR.glob(name+".wrapper.??????.exit"))
        if partial and (not status or x["state"]!="complete"):continue
        assert x["state"]=="complete"and x["total"]==x["done"]and len(status)==1 and int(status[0].read_text())==0,name
        m=load(p/"manifest.json");deps=set();items=[];count=size=0
        for path,key in m["inputs"].items():
            q=Path(path);assert digest(q)==key,(name,q.name)
            if q.is_relative_to(DIR):
                first=q.relative_to(DIR).parts[0]
                if first in allgraphs:deps.add(first)
        assert deps<=allgraphs[name],(name,deps-allgraphs[name])
        for k,v in m["spec"].items():
            q=p/k;ready=verify(q);node=q/"done.json";r=load(node)
            assert (ready/"result.json").is_file()and (q/r["attempt"]/"log").is_file()
            assert not r["exit"]and load(q/r["attempt"]/"exit.json")==r
            assert Path(r["command"][2]).name==v["script"]and r["command"][3:]==list(map(str,v["args"]))
            assert r["deps"]=={d:digest(p/d/"done.json")for d in v["deps"]}
            for path,(n,key)in r["files"].items():
                size+=n;count+=1
                if Path(path).suffix in (".csv",".json"):signed.add(key)
            items.append((k,digest(node)))
        assert len(items)==x["total"]
        graphs.append(dict(graph=name,done=str(len(items)),outputs=str(count),bytes=str(size),requires="|".join(sorted(deps)),
              manifest=digest(p/"manifest.json"),receipts=sha(json.dumps(sorted(items)).encode())))
    for p in sorted(DIR.glob("ucqueue_*")):
        if partial and not (p/"exit").exists():continue
        if p.name=="ucqueue_support":
            assert int((p/"exit").read_text())==1 and list(load(p/"plan.json"))==["uyclock"]
            continue
        if p.name=="ucqueue_ceiling":
            assert int((p/"exit").read_text())==1 and list(load(p/"plan.json"))==["urall"]
            continue
        assert int((p/"exit").read_text())==0,p.name
        u=load(p/"upstream.json");v=load(p/"plan.json")
        for f,h in u["files"].items():assert digest(SRC/f)==h,(p.name,f)
        for q in u["wait"]:assert int((location(q)[0]/"exit").read_text())==0
        invoked+=list(v)
        queues.append(dict(queue=p.name,graphs="|".join(v),wait="|".join(u["wait"]),start=digest(p/"upstream.json"),
            plan=digest(p/"plan.json"),log=digest(p/"log")))
    if not partial:
        assert Counter(invoked)==Counter(allgraphs.keys())
        for f in files():
            if f.suffix in (".csv",".json"):assert digest(f)in signed,f.name
    return graphs,queues
def cells(k):
    parents=table(k+"_test_parents")
    rows=table(k+"_test_scores");proof=table(k+"_test_tests")
    methods=17 if k=="ue"else 11
    assert len(parents)==144*methods
    v={(int(q["root"]),int(q["parent"]),q["method"]):q for q in parents}
    assert len(v)==len(parents)
    roots=(4750031,4750032)if k=="ue"else (4760031,4760032)
    for (r,i,m),q in v.items():
        assert r in roots and i in range(144)and i%4 in (2,3)
        assert 0<=int(q["large"])<=int(q["joint"])<=int(q["task"])<=int(q["force"])
        assert int(q["joint"])==int(q["cells"]=="12")
    p={(r,i)for r,i,m in v}
    assert len(p)==144
    def match(r,i,t):
        return t=="all"or t==str(r)or t==("play"if i%4==2 else "reversal")
    groups={s:[(r,i)for r,i in p if match(r,i,s)]for s in ("all","play","reversal",*map(str,roots))}
    for t in rows:
        a=[v[r,i,t["method"]]for r,i in groups[t["group"]]]
        assert int(t["n"])==len(a)
        for c in ("joint","task","force","high","large","cells"):assert sum(int(q[c])for q in a)==int(t[c])
        same(sum(float(q["slide_mN"])for q in a)/len(a),t["slide_mN"])
    hp=[]
    for t in proof:
        d=[float(v[r,i,t["left"]][t["metric"]])-float(v[r,i,t["right"]][t["metric"]])for r,i in groups[t["group"]]]
        same(sum(d)/len(d),t["delta"])
        if t["p"]=="" :continue
        u=sum(x>0 for x in d);w=sum(x<0 for x in d);n=u+w
        assert u==int(t["higher"])and w==int(t["lower"])
        same(t["p"],min(1.,2*sum(math.comb(n,j)for j in range(min(u,w)+1))/(2**n)))
        if t["holm"]!="":hp.append((float(t["p"]),float(t["holm"])))
    assert len(hp)==(3 if k=="ue"else 2);q=0.
    for j,(pv,h)in enumerate(sorted(hp)):
        q=max(q,min(1.,pv*(len(hp)-j)));same(q,h)
def provenance():
    s=scalar("ua_old_result")
    assert s["pairs"]==833 and s["parents"]==142 and s["gap"]<1.e-8
    for t in table("ua_old_effects"):
        g=t["group"];v=take(table("ua_old_cause"),group=g)
        assert int(t["correct"])+int(t["miss"])==int(v["fail"])
        assert int(t["correct"])+int(t["false_alarm"])==int(t["alert"])
        assert int(v["rms"])+int(v["peaks"])-int(v["both"])==int(v["fail"])
        assert int(t["miss_high"])<=int(v["high"])
        z=take(table("uk_why_localize"),group=g,method=t["version"])
        assert int(z["same_hit"])<=int(z["any_hit"])==int(t["correct"])
    a=table("uk_extra_counts");assert len(a)==288
    for t in a:
        assert int(t["denied"])==sum(int(t[c])for c in ("motor","task","both"))
        assert int(t["attempts"])==sum(int(t[c])for c in ("denied","accepted","no_better"))
    deny=sum(int(t["denied"])for t in a)
    assert deny==5138 and sum(int(t["attempts"])for t in a)==8483
    assert sum(int(t["extra"])for t in a)==scalar("uk_extra_result")["extra"]==2609
    for f in ("ub_early","ub_late"):
        z=scalar(f+"_result");assert z["gap"]<1.e-7 and z["match"]<1.e-9
        r=table(f+"_summary")
        for key in ("surrogate","native"):
            assert sum(int(x["n"])for x in r if x["version"]==key and x["group"]=="all")==z["cases"]
    for f,r,n in (("uc",12,1150),("uk",3,1150),("uq",9,850)):
        a=table(f+"_fit_training");assert len(a)==r and all(int(q["steps"])==n for q in a)
        assert scalar(f+"_fit_result")["steps"]==r*n
    q=table("uk_fit_training")
    assert all(t["denied"]=="2831"and t["selected"]=="850"and t["n"]=="72"for t in q)
    assert int(take(table("uk_why_offers"),group="novel",kind="denied")["n"])+2831==deny
    for f in ("uc_held","uk_test"):
        assert scalar(f+"_result")["train_overlap"]==0
        for k in table(f+"_accept"):
            assert max(1,int(int(k["n"])*float(k["fraction"])))==int(k["accepted"])
            assert int(k["high"])<=int(k["raised"])<=int(k["accepted"])
    for q in table("uf_check_repeat"):
        assert sum(int(q[k])for k in ("never","sometimes","always"))==int(q["n"])
    for v in table("uf_check_noise"):
        if v["method"]=="true_tape":assert all(float(v[k])==0. for k in ("miss","false_alarm","high_missed","high_false","force_mN"))
def actuator():
    rates=table("ua2_test_scores");effects=table("ua2_test_effects")
    for p in effects:
        a=[take(rates,panel=p["panel"],group=p["group"],method=p[k],noise=p["noise"])for k in ("left","right")]
        same(float(a[1]["loss_mrad"])-float(a[0]["loss_mrad"]),p["net_mrad"])
    for p in table("uh_test_check"):
        same(float(p["initial_mrad"])+float(p["recourse_mrad"]),p["mean_mrad"])
        if p["gate"]=="all":
            a=take(effects,panel=p["panel"],group=p["group"],left="A5",right="N5",noise=p["noise"])
            same(a["net_mrad"],p["mean_mrad"]);assert a["changes"]==p["changed"]
    assert scalar("ua2_test_result")["logical"]==2*2048*256*12
def remaining():
    for r in table("ue_test_ledger"):
        assert int(r["actual"])-int(r["miss"])==int(r["pred"])-int(r["false_alarm"])
    assert scalar("ue_act_result")["budget"]<1.e-8 and scalar("ue_act_result")["prefix"]<1.e-8
    assert scalar("ug_solutions_result")["done"]==3456 and scalar("ug_test_result")["unresolved"]==0
    a=table("ue_test_scores")
    for p in table("ug_test_scores"):
        if p["method"]=="registered":
            t=take(a,method="dual",group=p["group"])
            for c in ("task","joint","high","cells","slide_mN"):same(t[c],p[c])
    for r in table("um_test_scores"):
        if r["method"]in ("selected","mixed","extended"):
            k={"selected":"learned_selected","mixed":"dual","extended":"expanded"}[r["method"]]
            z=take(a,method=k,group=r["group"])
            for c in ("task","joint","high","cells","slide_mN"):same(r[c],z[c])
    for p in table("uq_test_gates"):
        if p["method"]in ("always","continue"):
            k=p["candidate"]if p["method"]=="always"else "late"
            z=take(a,method=k,group="all")
            for c in ("task","joint","high","slide_mN"):same(p[c],z[c])
    for r in table("ur_menu_ceiling"):
        assert 0<=int(r["fixed"])<=int(r["switch"])<=int(r["any"])<=int(r["n"])
        assert int(r["ten_cells"])<=int(r["all_cells"])<=int(r["n"])*12
    t=scalar("ur_menu_result")
    assert t["total"]==scalar("ue_plan_result")["attempts"]
    assert t["additional"]+scalar("ue_act_result")["calls"]==t["total"]
    for f in ("ut","uw","ux","uy"):
        a=table(f+"_test_timing");r=scalar(f+"_test_result")
        assert len(a)==r["n"]==32 and r["ticks"]==2048
        assert sum(int(q["ready"])for q in a)==r["ready"]
        assert sum(int(q["miss"])for q in a)==r["miss"]and r["gap"]<1.e-8
        for t in a:
            limit=375.00001 if f=="uy"else 275.00001
            if int(t["ready"]):assert float(t["plan_ms"])<=limit and float(t["delivery_ms"])<=limit
            if not int(t["miss"]):assert float(t["plan_delta"])<1.e-7 and float(t["initial_delta"])<1.e-9
        assert len({(r["root"],r["parent"])for r in a})==32
def checks():
    provenance();actuator()
    for k in ("ue","uj"):cells(k)
    remaining()
def public(data=None):
    rows,graphs,queues=data or [read(p)for p in REG]
    assert index()==rows
    assert {v["graph"]for v in graphs}==set(order())
    assert Counter(g for q in queues for g in q["graphs"].split("|"))==Counter(order().keys())
    n=structure(data is not None);checks()
    print(json.dumps(dict(graphs=len(graphs),queues=len(queues),done=sum(int(v["done"])for v in graphs),
         outputs=sum(int(v["outputs"])for v in graphs),bytes=sum(int(v["bytes"])for v in graphs),files=len(rows),rows=n)))
if __name__=="__main__":
    assert __debug__
    mode=sys.argv[1]if len(sys.argv)>1 else "public"
    if mode=="--completed":print([len(a)for a in controlled(True)])
    else:
        if mode=="--freeze":
            assert not any(p.exists()for p in REG)
            data=[index(),*controlled()];public(data)
            for p,v in zip(REG,data):save(p,v)
        if mode=="--private":assert list(controlled())==[read(p)for p in REG[1:]]
        assert mode in ("--freeze","--private","public")
        public()
