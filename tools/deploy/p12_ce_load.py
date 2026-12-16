"""Compare two host-load windows without changing settings or pooling parents."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

from p12_ce_score import evidence, stats, ROOT, OUT
from p12_score import raw
from study import digest, csv_bytes, encode, atomic

STEM = OUT+"load_"


def compare(earlier, later, q_done, fixed):
    # Match configuration and every ideal decision. Keep the two timing
    # samples separate because an actual deadline can change the trajectory.
    a, x, h = raw(earlier)
    b, y, k = raw(later)
    assert a == b and a["mode"] in ("repeat","sharing")
    for field in ("actions","ideal"):
        np.testing.assert_array_equal(x[field], y[field])
    del x, y
    ps, ts, _, _ = evidence(later, q_done, fixed)
    return ps, ts, dict(first=h, second=k, mode=a["mode"], parents=a["parents"])


def build(args):
    args.out.mkdir(exist_ok=True, parents=True)
    rows, times, traces = [], [], []
    for first, second in zip(args.earlier,args.later,strict=True):
        p,t,h = compare(first,second,args.q_done,args.fixed)
        rows.extend(p)
        times.extend(t)
        traces.append(h)
    report,pairs=stats(rows)
    files={}
    for key, entries in (("parents", rows),("summary",report),("pairs",pairs),("timing",times)):
        data = csv_bytes(entries)
        atomic(args.out/(STEM+key+".csv"),data)
        files[key] = digest(data)
    atomic(args.out/(STEM+"receipt.json"), encode(dict(windows=traces,results=files)))


def check(folder):
    meta = json.loads((folder/(STEM+"receipt.json")).read_bytes())
    reference = json.loads((folder/(OUT+"receipt.json")).read_bytes())
    for item in meta["windows"]:
        assert reference["runs"][item["mode"]]["choices"]==item["first"]
    def read(key):
        path = folder/(STEM+key+".csv")
        assert digest(path.read_bytes().replace(b"\r\n",b"\n"))==meta["results"][key]
        with path.open(encoding="utf8") as f:
            return list(csv.DictReader(f))
    ps = read("parents")
    with (folder/(OUT+"parents.csv")).open(encoding="utf8") as f:
        base = {(r["panel"],r["method"],r["parent"]):r for r in csv.DictReader(f)}
    for r in ps:
        before = base[r["panel"],r["method"],r["parent"]]
        assert r["first"]==before["first"] and r["ideal"]==before["ideal"]
    report,pairs=stats(ps)
    for rows,key in ((report,"summary"),(pairs,"pairs")):
        published = read(key)
        assert len(rows)==len(published)
        for rec, stored in zip(rows,published):
            for name,val in rec.items():
                if isinstance(val,str):
                    assert stored[name]==val
                else:
                    np.testing.assert_allclose(float(stored[name]),val,atol=1e-8,rtol=1e-8)
    times = read("timing")
    for t in times:
        assert int(t["attempted"])==sum(int(t[k]) for k in ("primary","fallback","failures"))
        if t["phase"]=="all":
            r=next(r for r in report if r["panel"]==t["panel"] and r["task"]==0
                   and r["method"]==t["method"])
            for k in ("attempted","fallback","failures"):
                assert int(t[k])==r[k]
    print("PASS",len(ps),"unchanged ideal parent rows,",len(times),"second-window timing rows.")


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--q-done",type=Path)
    cli.add_argument("--fixed",type=Path)
    cli.add_argument("--earlier",nargs="+",type=Path)
    cli.add_argument("--later",nargs="+",type=Path)
    cli.add_argument("--out",type=Path)
    args=cli.parse_args()
    if args.earlier:
        if not args.later or not args.out:
            cli.error("provide a matching set of later runs and output directory")
        build(args)
    else:
        check(ROOT/"results")
