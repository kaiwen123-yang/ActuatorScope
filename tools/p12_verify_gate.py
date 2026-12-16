"""Audit P12B/D/R public parent statistics without simulator or private outputs."""
from pathlib import Path
import csv
import json
import hashlib
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
R = ROOT/"results"


def rows(k):
    with (R/f"p12_{k}.csv").open(encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def audit():
    frozen = json.loads((R/"p12_screen_lock.json").read_text())
    for name,h in [*frozen["code"].items(),("p12_screen.py",frozen["score"])]:
        path = ROOT/"tools"/("p12_identify.py" if name=="identify" else name)
        assert hashlib.sha256(path.read_bytes().replace(b"\r\n",b"\n")).hexdigest()==h,path
    expected = {(r["program"],r["task"]):r for r in frozen["ties"]}
    assert len(expected)==8
    for stage,a,b in [("pilot",0,64),("dev",0,1024),("repeat",1024,1536)]:
        raw = rows("screen_"+stage)
        parent = rows("screen_"+stage+"_parents")
        assert len(raw)==960 and len(parent)==(b-a)*6
        keys = {(x["program"],int(x["lag_ms"]),int(x["parent"])) for x in parent}
        assert keys=={(v,l,p) for v in ("original","excited") for l in (0,16,24) for p in range(a,b)}
        for r in raw:
            n = (b-a)//4
            assert int(r["parents"])==n
            h = float(r["H_mrad"])
            m = int(r["matched"])
            d = int(r["different"])
            assert d<=m<=int(r["pairs"])
            check = [float(r["max_share"])<=.5,h>=10*float(r["MDD_mrad"]),
                    float(r["A3_difference"])>=.20*h if h else None,d/m>=.10 if m else None]
            items = ["NA" if x is None else "pass" if x else "fail" for x in check]
            assert items==[r[f"A{i}"] for i in range(1,5)]
            assert (r["joint"]=="pass")==all(v=="pass" for v in items)
            if stage!="pilot" and r["law"]=="all":
                assert int(r["fixed_on_dev"])==expected[r["program"],int(r["task"])]["fixed"]
            if r["law"]!="all" or r["rule"]!="tolerance":
                continue
            subset = [p for p in parent if p["program"]==r["program"] and
                      p["task"]==r["task"] and p["lag_ms"]==r["lag_ms"]]
            assert len(subset)==n
            assert m==sum(int(x["matched"]) for x in subset)
            assert d==sum(int(x["different"]) for x in subset)
            regret = np.array([[float(x[f"loss{i}"]) for i in range(7)] for x in subset])
            diff = np.array([float(x["G1"])-float(x[r["model"]]) for x in subset])
            np.testing.assert_allclose([h,float(r["A3_margin"])],[regret.mean(0).min(),diff.mean()-.2*h],atol=1e-7)
        print(stage,len(keys),"parent conditions and 960 gate rows verified")
    entries = rows("conflict")
    assert len(entries)==192
    for i in range(0,192,4):
        a,b,c,total = entries[i:i+4]
        assert [x["group"] for x in [a,b,c,total]]==["conflict","shared","unmatched","all"]
        for key in ("pairs","G1_minus_GN4_share","G0_minus_GN4_share","fixed_minus_GN4_share"):
            np.testing.assert_allclose(sum(float(x[key]) for x in (a,b,c)),float(total[key]),atol=1e-7)
    print("48 matched/unmatched decompositions consistent")


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("assertions required")
    audit()
