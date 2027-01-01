"""Audit V publications. Public verification uses Python standard library only."""
import sys,json,math,csv,re,hashlib,subprocess
from pathlib import Path
from collections import Counter
from vz_replay import order
ROOT=Path(__file__).resolve().parents[2]
SRC=ROOT/"tools/r39"
REP=ROOT/"experiments/r39"
REG=[REP/("vz_"+n+".csv")for n in ("index","graphs","queues")]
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
    scripts=sorted([*SRC.glob("v?_*.py"),*(p for p in SRC.glob("mx_v*.py")if p.name!="mx_verify_direction.py")])
    results=sorted(p for p in REP.glob("v?_*")if p not in REG and p.suffix in (".md",".csv",".svg",".json"))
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
    from vc_queue import location
    allgraphs=order();signed=set();graphs=[];queues=[];invoked=[]
    dirs={p.parent.name for p in DIR.glob("v*/manifest.json")}
    if not partial:assert (set(allgraphs)|{"vpbridge"})==dirs
    if "vpbridge" in dirs:
        p=DIR/"vpbridge";s=summary(p)
        assert s["state"]=="failed"and len(s["failed"])==141 and s["done"]==3 and s["blocked"]==["summary"]
        assert int((DIR/"vcqueue_usecurve"/"exit").read_text())==1
        for key in s["failed"]:
            assert "rep*2,0,:33" in (p/key/"run001"/"log").read_text()
            assert load(p/key/"run001"/"exit.json")["exit"]!=0 and not(p/key/"done.json").exists()
        for node in p.glob("*/done.json"):verify(node.parent)
        assert len(list(p.glob("*/done.json")))==3
        for path,val in load(p/"manifest.json")["inputs"].items():assert digest(Path(path))==val
        dirs.remove("vpbridge")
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
                if name!="vmbound"and Path(path).suffix in (".csv",".json"):signed.add(key)
            items.append((k,digest(node)))
        assert len(items)==x["total"]
        graphs.append(dict(graph=name,done=str(len(items)),outputs=str(count),bytes=str(size),requires="|".join(sorted(deps)),
              manifest=digest(p/"manifest.json"),receipts=sha(json.dumps(sorted(items)).encode())))
    for p in sorted(DIR.glob("vcqueue_*")):
        if partial and not (p/"exit").exists():continue
        if p.name=="vcqueue_usecurve":
            assert int((p/"exit").read_text())==1 and list(load(p/"plan.json"))==["vpbridge"]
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
def clocks():
    for k in ("vg","vk","vl"):
        a=table(k+"_test_cases");v=table(k+"_test_decisions");r=scalar(k+"_test_result")
        assert len(a)==r["n"]==32 and r["plans"]==len(v)==96 and r["ticks"]==2048
        assert len({(t["r"],t["i"],t["tick"])for t in v})==96
        assert sum(int(t["ready"])for t in v)==r["ready"]==sum(int(t["ready"])for t in a)
        assert sum(int(t["misses"])for t in a)==r["miss"]and r["gap"]<1.e-9 and r["parity"]<1.e-7
        for t in v:
            if int(t["ready"]):assert float(t["plan_ms"])<=275.00001 and float(t["dispatch_ms"])<=275.00001
        if k=="vl" and r["ready"]==96:assert max(float(t["abs_umrad"])for t in a)<.1
def single():
    a=table("va_test_scores");b=table("va_test_effects")
    for t in b:
        u=[take(a,group=t["group"],panel=t["panel"],method=t[k])for k in ("reference","method")]
        same(float(u[0]["loss_mrad"])-float(u[1]["loss_mrad"]),t["net_mrad"])
    for t in table("vm_limit_bounds"):
        n=2048 if t["panel"]=="all"else 1024
        assert n==int(t["parents"])and int(t["total"])==n*8*(24 if t["group"]=="primary"else 8)
        ref=take(b,group=t["group"],panel=t["panel"],method="A"+t["packet"],reference="N"+t["packet"])
        assert int(ref["changes"])==int(t["changed"])
        assert float(t["posterior_gap_mrad"])<=float(t["static_gap_mrad"])+1.e-9
    assert scalar("va_test_result")["logical"]==2048*32*8*13
def arm(t):
    prefix=t+"_test_";parents=table(prefix+"parents")
    key=("group","method");panel=table(prefix+"scores")
    arms={r["method"]for r in panel};cases={}
    for r in parents:
        k=(int(r["root"]),int(r["parent"]),r["method"])
        assert k not in cases;cases[k]=r
        assert 0<=int(r["large"])<=int(r["joint"])<=int(r["task"])<=int(r["force"])
        assert int(r["joint"])==int(int(r["cells"])==12)
    assert len(cases)==len(arms)*144
    def matches(g):
        def accept(r,i):
            if g=="all":return True
            if g.isdigit():return r==int(g)
            if g in ("known","novel"):return (i%4>=2)==(g=="novel")
            return i%4==("memory","rate","play","reversal").index(g)
        return [(r,i)for r,i,k in cases if k=="hold"and accept(r,i)]
    cache={g:matches(g)for g in set(z["group"]for z in panel)}
    for row in panel:
        ids=cache[row["group"]];rows=[cases[r,i,row["method"]]for r,i in ids]
        assert len(rows)==int(row["n"])
        for f in ("joint","large","task","force","cells","over5"if t=="ve"else"high"):
            assert sum(int(q[f])for q in rows)==int(row[f]),(t,f,row)
        same(sum(float(q["slide_mN"])for q in rows)/len(rows),row["slide_mN"])
    for q in table(prefix+dict(ve="pairs",vi="paired",vn="tests")[t]):
        ids=cache[q["group"]]
        d=[float(cases[r,i,q["left"]][q["metric"]])-float(cases[r,i,q["right"]][q["metric"]])for r,i in ids]
        same(sum(d)/len(d),q["delta"])
        if not q["p"]:continue
        up=sum(z>0 for z in d);dn=sum(z<0 for z in d)
        assert up==int(q.get("higher",q.get("better")))and dn==int(q.get("lower",q.get("worse")))
        x=up+dn
        same(q["p"],min(1.,2.*sum(math.comb(x,i)for i in range(min(up,dn)+1))/(2**x)))
def checks():
    for t in ("ve","vi","vn"):arm(t)
    clocks();single()
    for prefix,amount,steps in (("vb",9,1750),("vp",12,650)):
        items=table(prefix+"_fit_training")
        assert len(items)==amount and all(int(r["steps"])==steps for r in items)
        assert len({(a["kind"],a["seed"],a.get("fold",""))for a in items})==amount
        assert scalar(prefix+"_fit_result")["steps"]==steps*amount
    assert sum(int(x["steps"])for x in table("vb_fit_training"))==15750
    assert scalar("vb_set_result")["calls"]==3600 and scalar("vb_test_result")["causal"]<1.e-8
    for row in table("vf_test_energy"):same(row["energy"],float(row["common"])+float(row["specific"]),1.e-13)
    for r in table("vf_test_risk"):assert int(r["false_clear"])+int(r["false_alarm"])<=int(r["pairs"])
    for k in ("vi_run_result","vn_run_result"):
        r=scalar(k);assert max([r.get(m,0)for m in ("prefix","over","gap","same")])<1.e-8
    v=table("vi_more_draws")
    for q in table("vi_more_scores"):
        z=[r for r in v if r["method"]==q["method"]and (int(r["draw"])<2)==(q["group"]=="original")]
        for f in ("joint","task","large","high","cells"):assert int(q[f])==sum(int(r[f])for r in z)
    assert scalar("vp_fit_result")["runs"]==12 and scalar("vp_fit_result")["steps"]==7800
    assert scalar("vp_xfer_result")["active"]==scalar("vp_eval_result")["active"]
    for k in ("level","intervention"):
        for g in ("known","novel","all"):
            a=[x for x in table("vp_eval_risk")if x["method"]==k and x["group"]==g]
            assert len(a)==3 and len({q["accept"]for q in a})==1
            for t in a:assert 0<=int(t["passed_increase"])<=int(t["accept"])<=int(t["n"])
    a=table("vp_eval_threshold")
    assert len(a)==4 and all(x["training"]!=x["target"]and int(x["parents"])==36 for x in a)
    for t in a:
        assert int(t["accept"])<=int(t["target_pairs"])
    for g in ("all","known","novel"):
        s=take(table("vf_test_risk"),group=g,method="mean")
        v=take(table("vo_test_guard"),group=g,rule="mean")
        assert int(s["raised"])==int(v["increased"]) and int(s["clear"])==int(v["pairs"])
    for group in ("known","novel","all"):
        z=[x for x in table("vo_test_levels")if x["group"]==group]
        assert all(int(t["increased"])>=int(w["increased"])for t,w in zip(z,z[1:]))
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
