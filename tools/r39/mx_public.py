"""Validate the public MX results without private data, plus an optional D57 provenance check."""
import ast,csv,hashlib,json,sys,re
from pathlib import Path
from xml.etree import ElementTree
from mx_panel import render

TOP=Path(__file__).resolve().parents[2]
E=TOP/"experiments/r39"
INDEX=E/"mx_public_index.csv"
DERIVED={
 "mx_audit.py":"interactions pairs stiffness support totals",
 "mx_crossaudit.py":"cross crossdiff opportunity",
 "mx_verify_direction.py":"gradient guard margin_parents",
 "mx_paircheck.py":"recovered recovered_pairs",
 "mx_touchaudit.py":"scale_cells scale_pairs touch",
 "mx_ablation.py":"tune tune_counts",
 "mx_joint_audit.py":"available joint",
 "mx_suite.py":"receipts rollup",
 "mx_public.py":"space",
}
def sha(f):
    with Path(f).open("rb") as fp:return hashlib.file_digest(fp,"sha256").hexdigest()

def catalog():
    from mx_suite import DIR,checksum,profile,validate,verify
    for graph,*_ in profile()[0]:validate(graph)
    refs={}
    for f in sorted(DIR.glob("*/*/done.json")):
        s=checksum(f)
        for title,(size,h) in s["files"].items():
            refs[h]=(f.parent.parent.name,f.parent.name,title)
    for file in sorted(E.glob("mx_*")):
        if file==INDEX or file.suffix not in (".json",".csv"):continue
        h=sha(file)
        if h in refs:
            group,job,title=refs[h]
            origin=group+"/"+job+"/"+title
            kind="job"
        else:
            src=[key for key,items in DERIVED.items() if file.stem[3:] in items.split()]
            assert len(src)==1,(file,src)
            # The controlled export is compared by bytes. Algorithms differ across studies.
            assert any(sha(f)==h for f in DIR.glob("tables*/*") if f.is_file() and f.stat().st_size==file.stat().st_size),file
            if file.name=="mx_space.json":
                raw=lambda k:json.loads((verify(DIR/k/"summary")/"result.json").read_text())
                assert json.loads(file.read_text())==dict(upper=raw("space"),branches=raw("branches"))
            origin=src[0];kind="derived"
        yield dict(file=file.name,sha256=h,bytes=file.stat().st_size,kind=kind,source=origin)

def verify_public():
    read=lambda f:json.loads((E/f).read_text(encoding="utf8"))
    with INDEX.open(encoding="utf8") as f:rows=list(csv.DictReader(f))
    counted={r["file"] for r in rows}
    files={p.name for p in E.glob("mx_*") if p.suffix in (".csv",".json") and p!=INDEX}
    assert files==counted and len(counted)==len(rows)
    lines=0
    for r in rows:
        p=E/r["file"]
        assert p.stat().st_size==int(r["bytes"]) and sha(p)==r["sha256"],p
        if p.suffix==".csv":
            with p.open(encoding="utf8")as f:
                parsed=csv.reader(f)
                header=next(parsed)
                assert len(set(header))==len(header),p
                for v in parsed:
                    assert len(v)==len(header) and not {"inf","-inf","nan"}.intersection(s.lower() for s in v),p
                    lines+=1
        else:read(p.name)
    led=read("mx_rollup.json")
    with (E/"mx_receipts.csv").open(encoding="utf8")as f:stages=list(csv.DictReader(f))
    assert len(stages)==led["entries"]
    for source,target in (("successful","checks"),("files","files"),("bytes","bytes")):
        assert sum(int(r[source])for r in stages)==led[target]
    assert read("mx_training.json")["full"]==24 and read("mx_tune.json")["training"]["updates"]==30720
    assert read("mx_joint.json")["summary"]["combinations"]==12
    assert read("mx_field.json")["windows"]["validation"]==5053
    assert read("mx_stream.json")["all_ticks"]["n"]==38912
    assert read("mx_recovered.json")["ten_duplicate"]==512
    assert read("mx_exact.json")["parents"]==4096
    assert (E/"mx_panel.svg").read_text(encoding="utf8")==render()
    ElementTree.parse(E/"mx_panel.svg")
    for p in (TOP/"tools/r39").glob("mx_*.py"):ast.parse(p.read_text(encoding="utf8"))
    for p in E.glob("mx_*.md"):
        for href in re.findall(r'\]\(([^) ]+)\)',p.read_text(encoding="utf8")):
            if href.startswith(("http:","https:","#")):continue
            dest=(E/href.split("#")[0]).resolve()
            assert dest.is_relative_to(TOP) and dest.exists(),(p,href)
    print("Public audit",len(rows),"artifacts",sum(r["kind"]=="job"for r in rows),
          "job copies",lines,"CSV data rows",led["checks"],"valid jobs")

if __name__=="__main__":
    if not __debug__:raise RuntimeError("assertions required")
    if "--emit" in sys.argv:
        rows=list(catalog())
        with INDEX.open("x",encoding="utf8",newline="")as f:
            w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator="\n")
            w.writeheader();w.writerows(rows)
    verify_public()
