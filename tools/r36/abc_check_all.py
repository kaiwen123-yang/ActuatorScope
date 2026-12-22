"""Cross-check the public ABC1 summaries and optional protected D57 receipts."""
from pathlib import Path
import hashlib,json,sys
import numpy as np
ROOT=Path(__file__).resolve().parents[2]
DATA=ROOT/"experiments/r36"
def sha256(f):
    with f.open("rb") as fp:return hashlib.file_digest(fp,"sha256").hexdigest()
def read(tag):
    return json.loads((DATA/f"abc_{tag}.json").read_text())
def verify_public():
    cfg=json.loads((ROOT/"config/r36.json").read_text())
    for name,v in cfg["sha256"].items():assert sha256(ROOT/name)==v
    lock=read("locked")
    assert len(lock["models"])==24
    for name,digest in lock["code"].items():
        assert sha256((DATA if name.endswith(".md") else ROOT/"tools/r36")/name)==digest
    reports=[f for f in DATA.glob("abc_*.json") if f.stem!="abc_locked"]
    for f in reports:
        d=json.loads(f.read_text())
        assert d["scope"]=="development_only" and d["hardware"] is False and d["sealed"] is False
    assert len(reports)==25
    limit=read("limit_check")["groups"]
    for v in limit.values():
        assert v["pairs"]==v["parents"]*64 and max(v["positive_pairs"])<=v["identical"]<=v["pairs"]
        np.testing.assert_allclose(v["lower_bound"][2]-v["lower_bound"][0],v["change"])
    for group in read("reset")["views"].values():
        for view in group.values():
            for tag,results in view["contrasts"].items():
                first,second=map(int,tag.split("-"))
                np.testing.assert_allclose(view["regret"][first]-view["regret"][second],results["gain"],atol=1e-9)
                assert results["better"]+results["worse"]<=results["switch"]<=2048
    for root in ("dev","fresh","shift"):
        r=read("result_"+root)
        assert r["score"]==sha256(ROOT/"tools/r36/abc_score.py")
        for q in r["summary"].values():
            for m in ("joint","robust"):
                o=q["results"][m]
                np.testing.assert_allclose(o["cost"],o["tracking"]+2*(o["current"]+o["shaft"]),atol=1e-9)
                np.testing.assert_allclose(o["regret"]-o["live_regret"],q["contrasts"][m+"_live_gain"]["gain"],atol=1e-9)
    for tag in ("match","offset"):
        v=read("loop_"+tag);diag=read("feedback_"+tag)
        assert v["parents"]==diag["parents"]==1024
        for ch,q in v["views"].items():
            s=diag["groups"][ch]["gain"]
            np.testing.assert_allclose(q["comparisons"]["lock-robust"]["delta"],s["combined"]["mean"],atol=1e-9)
            np.testing.assert_allclose(sum(s[k]["mean"][0] for k in ("force","device","interaction")),s["combined"]["mean"][0])
    for tag in ("new1","new2","extra"):
        z=read("adaptive_"+tag);g=read("point_"+tag)
        for ch,q in z["table"].items():
            for v,r in q.items():
                np.testing.assert_allclose(r["results"]["wide"]["regret"],g["summary"][ch][v]["wide"]["regret"])
                if tag!="extra" and v!="paired":
                    t=read("lattice_"+tag)["table"][ch]["views"][v]
                    np.testing.assert_allclose(t["mean"]["wide"],r["results"]["wide"]["regret"])
    for tag in ("info","fresh"):
        for group in read("value_"+tag)["summary"].values():
            for d in group.values():np.testing.assert_allclose(sum(d["shapley"]),d["total"],atol=1e-9)
    for root in (370141,370142):
        for group in read("ortho_"+str(root))["summary"].values():
            for s in ("0.5","1.0","1.5"):
                d=group[s];np.testing.assert_allclose(sum(d["share"]),1.,atol=1e-9)
    print(len(reports),"reports, locked protocol, training sources and cross-table checks passed")
    return reports
def private(reports):
    import abc_verifylock as lock,abc_loop as l,abc_loop_score as ls
    import abc_support as s,abc_allocation as m,abc_ortho as o
    s.GROUPS["extra"]=(370124,2048)
    assert lock.manifest()==read("locked")
    for f in reports:assert sha256(f)==sha256(l.OUT/f.name)
    for tag in ("match","offset"):
        a=ls.read(tag)
        np.testing.assert_allclose(a[:,:,6:,:,:].mean((0,1,2,3))[:6],read("loop_"+tag)["views"]["balanced"]["results"]["joint"]["mean"])
    for tag in s.GROUPS:
        for f in s.files(tag):
            with np.load(f) as data:
                np.testing.assert_array_equal(data["sig"],s.source())
                assert int(data["seed"])==s.GROUPS[tag][0]
            if tag not in ("fit","extra"):
                with np.load(m.DIR/f.name) as z:
                    np.testing.assert_array_equal(z["sig"],[sha256(f),*m.lineage(),*[sha256(m.path(seed))for seed in m.SEEDS]])
    for root in o.ROOTS:
        for i in range(0,2048,o.BS):
            with np.load(o.dest(root,i)) as f:np.testing.assert_array_equal(f["sig"],o.signature())
    import abc_reset as cr,abc_info as info,abc_point as pt,abc_plant as p
    sig=[sha256(Path(m.__file__)) for m in (cr,p,pt,info)]
    inputs=[]
    for j in range(0,2048,16):
        with np.load(cr.FOLDER/f"{j:04d}.npz") as z:
            np.testing.assert_array_equal(z["sig"],sig)
            inputs.append(z["data"])
    x=np.concatenate(inputs)
    for i,view in enumerate(("clean","coarse")):
        for j,ratio in enumerate(("0.5","1.0","1.5")):
            np.testing.assert_allclose(x[:,i,:,j,0].mean(0),read("reset")["views"][view][ratio]["regret"])
    print("D57 raw signatures, 27 weights and all public/controlled summaries verified")
if __name__=="__main__":
    files=verify_public()
    if "--receipts" in sys.argv:private(files)
